"""The content router's compression cache stays within its memory budget."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from headroom.cache.result_store import ResultStore, open_result_store
from headroom.transforms.content_router import (
    CompressionCache,
    ContentRouter,
    ContentRouterConfig,
    content_cache_key,
)


@pytest.mark.parametrize("disk", [False, True])
@pytest.mark.parametrize("skip_method", ["mark_skip", "move_to_skip"])
def test_a_new_result_supersedes_an_older_skip(tmp_path, disk, skip_method):
    store = ResultStore(tmp_path / "cache.db", 1800) if disk else None
    cache = CompressionCache(store=store)
    getattr(cache, skip_method)("same")
    cache.put("same", "compressed", 0.4, "kompress")

    assert not cache.is_skipped("same")
    assert cache.get("same") == ("compressed", 0.4, "kompress")
    assert cache.skip_size == 0


def test_first_sight_skips_do_not_issue_sqlite_writes(tmp_path):
    store = ResultStore(tmp_path / "cache.db", 1800)
    cache = CompressionCache(store=store)
    statements = []
    store._db.set_trace_callback(statements.append)
    for i in range(100):
        cache.mark_skip(f"new-{i}")
    assert cache.skip_size == 100
    assert statements == []


def test_results_stay_within_the_memory_budget_least_recently_used_first():
    cache = CompressionCache(max_bytes=10_000)
    for i in range(100):
        cache.put(f"k{i}", "x" * 1000, 0.5, "kompress")
        cache.get("k0")  # k0 stays recently used
    assert cache.stats["cache_bytes"] <= 10_000
    assert cache.get("k0") is not None
    assert cache.get("k1") is None  # evicted, not kept forever


def test_an_evicted_result_comes_back_from_disk_unchanged(tmp_path):
    cache = CompressionCache(max_bytes=3_000, store=ResultStore(tmp_path / "c.db", 1800))
    cache.put("first", "compressed once", 0.4, "kompress")
    for i in range(10):
        cache.put(f"k{i}", "y" * 1000, 0.5, "kompress")
    # Out of memory, but read back: no second compression, same bytes.
    assert cache.get("first") == ("compressed once", 0.4, "kompress")
    assert cache.stats["cache_disk_hits"] == 1


def test_the_skip_set_is_bounded_too():
    cache = CompressionCache(max_bytes=1024 * 1024)
    for i in range(50_000):
        cache.mark_skip(f"s{i}")
    assert cache.skip_size <= 2000
    assert cache.is_skipped("s49999")


def test_keys_are_the_same_in_every_process():
    code = (
        "from headroom.transforms.content_router import content_cache_key;"
        "print(content_cache_key('same text', 0.5, gated=True))"
    )
    other = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert other == content_cache_key("same text", 0.5, gated=True)
    assert content_cache_key("same text", 0.5) != other  # gated tool output kept apart


def test_stateless_mode_writes_no_cache_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv("HEADROOM_STATELESS", "1")
    assert open_result_store(1800) is None
    assert not (tmp_path / "compression_cache.db").exists()


def test_a_result_in_use_is_kept_and_an_idle_one_is_dropped(tmp_path, monkeypatch):
    # Nothing signals a session's end: a result expires once unused for the
    # ttl, from memory and from disk, while a session still reading it keeps it.
    import time as time_module

    clock = [1000.0]
    monkeypatch.setattr(time_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time_module, "time", lambda: clock[0])
    store = ResultStore(tmp_path / "c.db", ttl_seconds=100)
    cache = CompressionCache(ttl_seconds=100, store=store)
    cache.put("live", "kept", 0.5, "kompress")
    cache.put("idle", "dropped", 0.5, "kompress")
    for _ in range(5):  # 'live' is read every 60 s, for 300 s
        clock[0] += 60
        assert cache.get("live") is not None
    assert cache.get("idle") is None
    assert store.get(cache._namespace + "idle") is None
    assert store.get(cache._namespace + "live") == ("kept", 0.5, "kompress")


def test_routers_configured_differently_never_share_output(tmp_path, monkeypatch):
    # The proxy can run two routers (per-provider Kompress overrides), and a
    # restart can change settings; both read the same file.
    monkeypatch.setenv("HEADROOM_COMPRESSION_CACHE_PATH", str(tmp_path / "c.db"))
    lossy = ContentRouter(ContentRouterConfig(result_cache_disk=True))
    lossless = ContentRouter(ContentRouterConfig(result_cache_disk=True, lossless=True))
    lossy._cache.put("k", "lossy output", 0.3, "kompress")
    assert lossless._cache.get("k") is None
    same = ContentRouter(ContentRouterConfig(result_cache_disk=True))
    assert same._cache.get("k") == ("lossy output", 0.3, "kompress")


def test_the_namespace_is_the_same_in_every_process():
    code = (
        "from headroom.transforms.content_router import ContentRouterConfig, _config_namespace;"
        "print(_config_namespace(ContentRouterConfig()))"
    )
    seen = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**__import__("os").environ, "PYTHONHASHSEED": seed},
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert len(seen) == 1


def test_a_broken_database_is_a_miss_not_a_failed_request(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(store=store)
    store._db.close()
    cache.put("k", "text", 0.5, "kompress")  # no raise
    cache.clear()
    assert cache.get("k") is None


def test_a_result_pointing_at_a_ccr_original_is_not_kept_on_disk(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(store=store)
    cache.put("k", "first lines <<ccr:0123456789abcdef>>", 0.2, "x")
    assert store.get(cache._namespace + "k") is None


def test_a_nonfinite_budget_falls_back_instead_of_stopping_startup(monkeypatch):
    for raw in ("nan", "inf", "-5"):
        monkeypatch.setenv("HEADROOM_COMPRESSION_CACHE_MB", raw)
        assert CompressionCache().stats["cache_max_bytes"] == 64 * 1024 * 1024


def test_a_changed_compressor_setting_does_not_reuse_old_results(tmp_path, monkeypatch):
    # Settings the router reads from the environment, outside its config.
    monkeypatch.setenv("HEADROOM_COMPRESSION_CACHE_PATH", str(tmp_path / "c.db"))
    before = ContentRouter(ContentRouterConfig(result_cache_disk=True))
    before._cache.put("k", "made under the old setting", 0.3, "kompress")
    monkeypatch.setenv("HEADROOM_LOSSLESS_THEN_LOSSY", "1")
    after = ContentRouter(ContentRouterConfig(result_cache_disk=True))
    assert after._cache.get("k") is None


def test_a_marker_result_replacing_a_plain_one_removes_it_from_disk(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(max_bytes=4_000, store=store)
    cache.put("k", "plain result", 0.5, "kompress")
    cache.put("k", "first lines <<ccr:0123456789abcdef>>", 0.2, "x")
    for i in range(10):  # push "k" out of memory
        cache.put(f"filler{i}", "f" * 1000, 0.5, "kompress")
    assert cache.get("k") is None


def test_clear_also_clears_the_routers_rows_on_disk(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(store=store, namespace="ns1:")
    other = CompressionCache(store=store, namespace="ns2:")
    cache.put("k", "value", 0.5, "kompress")
    other.put("k", "theirs", 0.5, "kompress")
    cache.clear()
    assert cache.get("k") is None
    assert store.get("ns2:k") == ("theirs", 0.5, "kompress")


def test_an_older_put_never_undoes_a_newer_ones_disk_row(tmp_path):
    # A marker put admitted first but reaching the disk after a newer plain
    # put must not delete the plain result's row.
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(store=store)

    class NewerPutRunsFirst:
        def __init__(self) -> None:
            self._lock, self._pending = threading.Lock(), True

        def __enter__(self):
            if self._pending:  # between the marker's admit and its disk step
                self._pending = False
                cache.put("k", "plain output", 0.5, "text")
            self._lock.acquire()

        def __exit__(self, *exc):
            self._lock.release()

    cache._disk_lock = NewerPutRunsFirst()
    cache.put("k", "<<ccr:0123456789abcdef 3_rows_offloaded>>", 0.5, "text")
    assert store.get(cache._namespace + "k")[0] == "plain output"


def test_a_cache_without_a_namespace_clears_only_its_own_rows(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    mine = CompressionCache(store=store)
    other = CompressionCache(store=store, namespace="router-b:")
    mine.put("a", "result a", 0.5, "text")
    other.put("b", "result b", 0.5, "text")
    mine.clear()
    assert store.get("router-b:b") is not None


@pytest.mark.parametrize("invalidate", ["clear", "move_to_skip"])
@pytest.mark.parametrize("replacement", [False, True])
def test_a_queued_disk_write_cannot_restore_an_invalidated_result(
    tmp_path, invalidate, replacement
):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(store=store, namespace="router:")
    waiting, release = threading.Event(), threading.Event()
    real = cache._disk_lock

    class PauseFirstWrite:
        pending = True

        def __enter__(self):
            if self.pending:
                self.pending = False
                waiting.set()  # the old value is in memory but has not reached disk
                assert release.wait(5)
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    cache._disk_lock = PauseFirstWrite()
    writer = threading.Thread(target=cache.put, args=("k", "old", 0.5, "text"))
    writer.start()
    try:
        assert waiting.wait(5)
        if invalidate == "clear":
            cache.clear()
        else:
            cache.move_to_skip("k")
        if replacement:
            cache.put("k", "new", 0.25, "log")
    finally:
        release.set()
        writer.join(5)
    assert not writer.is_alive()

    expected = ("new", 0.25, "log") if replacement else None
    assert store.get("router:k") == expected
    # Reopening the actual SQLite tier must not resurrect the old value.
    reopened = CompressionCache(store=ResultStore(tmp_path / "c.db", 1800), namespace="router:")
    assert reopened.get("k") == expected


def test_newer_put_with_identical_text_keeps_its_disk_metadata(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(store=store)
    real = cache._disk_lock

    class NewerPutRunsFirst:
        pending = True

        def __enter__(self):
            if self.pending:
                self.pending = False
                cache.put("k", "same", 0.25, "log")
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    cache._disk_lock = NewerPutRunsFirst()
    cache.put("k", "same", 0.5, "text")
    assert store.get(cache._namespace + "k") == ("same", 0.25, "log")


def test_a_read_started_during_skip_cannot_restore_the_result(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(store=store)
    cache.put("k", "old", 0.5, "text")
    real = cache._lock
    reads = []

    class ReadAfterUnlock:
        pending = True

        def __enter__(self):
            return real.__enter__()

        def __exit__(self, *exc):
            real.__exit__(*exc)
            if self.pending:
                self.pending = False
                # Schedule the read at the first opportunity after memory's
                # critical section, before move_to_skip can do anything else.
                reads.append(cache.get("k"))

    cache._lock = ReadAfterUnlock()
    cache.move_to_skip("k")

    assert reads == [None]
    assert cache.get("k") is None
    assert cache.is_skipped("k")
    assert store.get(cache._namespace + "k") is None


def test_a_disk_read_in_flight_never_replaces_a_newer_put(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(max_bytes=600, store=store)
    cache.put("k", "old", 0.5, "text")
    cache.put("other", "z" * 300, 0.5, "text")  # evicts k from memory
    read_done, release = threading.Event(), threading.Event()
    real_get = store.get

    def paused_get(key):
        found = real_get(key)
        store.get = real_get  # pause only the first read
        read_done.set()
        assert release.wait(5)
        return found

    store.get = paused_get
    results = []
    reader = threading.Thread(target=lambda: results.append(cache.get("k")))
    reader.start()
    assert read_done.wait(5)  # the read has "old" in hand
    cache.put("k", "new", 0.5, "text")
    release.set()
    reader.join(5)
    assert results == [("new", 0.5, "text")]
    assert cache.get("k") == ("new", 0.5, "text")
    assert store.get(cache._namespace + "k")[0] == "new"


def test_a_disk_read_during_clear_never_restores_a_cleared_result(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(max_bytes=600, store=store)
    cache.put("k", "old", 0.5, "text")
    cache.put("other", "z" * 300, 0.5, "text")  # evicts k from memory
    deleting, release = threading.Event(), threading.Event()
    real_clear_prefix = store.clear_prefix

    def paused_clear_prefix(prefix):
        deleting.set()
        assert release.wait(5)
        real_clear_prefix(prefix)

    store.clear_prefix = paused_clear_prefix
    clearer = threading.Thread(target=cache.clear)
    clearer.start()
    assert deleting.wait(5)  # memory cleared, disk row not yet deleted
    reader = threading.Thread(target=cache.get, args=("k",))
    reader.start()
    reader.join(0.5)  # finishes here unless clear() still holds it off
    release.set()
    clearer.join(5)
    reader.join(5)
    assert store.get(cache._namespace + "k") is None
    assert cache.get("k") is None


class PauseAfterFetch:
    """Stands in for a cache's ``_disk_read_lock``: the first ``pauses`` reads
    stop after their fetch, outside the lock and before admission."""

    def __init__(self, pauses: int) -> None:
        self._lock = threading.Lock()
        self.fetched = [threading.Event() for _ in range(pauses)]
        self.release = [threading.Event() for _ in range(pauses)]
        self._exits = 0

    def __enter__(self):
        self._lock.acquire()

    def __exit__(self, *exc):
        i, self._exits = self._exits, self._exits + 1
        self._lock.release()
        if i < len(self.fetched):
            self.fetched[i].set()
            assert self.release[i].wait(5)


def test_concurrent_disk_reads_of_one_key_each_return_the_result(tmp_path):
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(max_bytes=600, store=store)
    cache.put("k", "kept", 0.5, "text")
    cache.put("other", "z" * 300, 0.5, "text")  # evicts k from memory
    reads = cache._disk_read_lock = PauseAfterFetch(2)
    results: dict[str, object] = {}
    first = threading.Thread(target=lambda: results.update(first=cache.get("k")))
    second = threading.Thread(target=lambda: results.update(second=cache.get("k")))
    first.start()
    assert reads.fetched[0].wait(5)
    second.start()
    assert reads.fetched[1].wait(5)  # both reads in flight; the first finishes first
    reads.release[0].set()
    first.join(5)
    reads.release[1].set()
    second.join(5)
    assert results == {"first": ("kept", 0.5, "text"), "second": ("kept", 0.5, "text")}


def test_an_older_disk_read_never_replaces_a_later_reads_result(tmp_path):
    # Two workers share one store: a read that fetched earlier holds an older
    # row than one that fetched after the other worker's put.
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(max_bytes=600, store=store)
    other_worker = CompressionCache(store=store)
    cache.put("k", "old", 0.5, "text")
    cache.put("other", "z" * 300, 0.5, "text")  # evicts k from memory
    reads = cache._disk_read_lock = PauseAfterFetch(1)
    results = []
    reader = threading.Thread(target=lambda: results.append(cache.get("k")))
    reader.start()
    assert reads.fetched[0].wait(5)  # the first read has "old" in hand
    other_worker.put("k", "new", 0.5, "text")
    assert cache.get("k") == ("new", 0.5, "text")  # a later read admits "new"
    reads.release[0].set()
    reader.join(5)
    assert results == [("new", 0.5, "text")]
    assert cache.get("k") == ("new", 0.5, "text")


def test_a_read_that_fetches_later_is_never_outranked_by_an_older_row(tmp_path):
    # Read A is numbered before read B but fetches after another worker's
    # put: what A fetched is the newest row and must be what memory keeps.
    store = ResultStore(tmp_path / "c.db", 1800)
    cache = CompressionCache(max_bytes=600, store=store)
    other_worker = CompressionCache(store=store)
    cache.put("k", "old", 0.5, "text")
    cache.put("other", "z" * 300, 0.5, "text")  # evicts k from memory
    fetching, release = threading.Event(), threading.Event()
    real_get = store.get

    def paused_get(key):
        store.get = real_get  # pause only the first read, before it fetches
        fetching.set()
        assert release.wait(5)
        return real_get(key)

    store.get = paused_get
    results = []
    first = threading.Thread(target=lambda: results.append(cache.get("k")))
    first.start()
    assert fetching.wait(5)  # A is numbered; its fetch has not run
    second = threading.Thread(target=cache.get, args=("k",))
    second.start()
    second.join(0.5)  # B reads "old" here unless A's read holds it off
    other_worker.put("k", "new", 0.5, "text")
    release.set()
    first.join(5)
    second.join(5)
    assert results == [("new", 0.5, "text")]
    assert cache.get("k") == ("new", 0.5, "text")
    assert store.get(cache._namespace + "k")[0] == "new"


def test_a_result_that_expires_while_a_read_waits_is_not_returned(tmp_path, monkeypatch):
    # get() misses memory, then waits for the disk-read lock; a marker result
    # admitted meanwhile expires before the wait ends. Its second look at
    # memory must apply the same lifetime as the first, not return it.
    import time as time_module

    clock = [1000.0]
    monkeypatch.setattr(time_module, "monotonic", lambda: clock[0])
    cache = CompressionCache(store=ResultStore(tmp_path / "c.db", 1800), marker_ttl_seconds=1)
    waiting, real = threading.Event(), cache._disk_read_lock

    class SignalsWait:
        def __enter__(self):
            waiting.set()
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    cache._disk_read_lock = SignalsWait()
    results = []
    with real:
        reader = threading.Thread(target=lambda: results.append(cache.get("k")))
        reader.start()
        assert waiting.wait(5)
        cache.put("k", "head <<ccr:0123456789abcdef>>", 0.2, "x")
        clock[0] += 2
    reader.join(5)
    assert results == [None]
    assert cache.get("k") is None


def test_invalidate_drops_cached_result_without_marking_skipped():
    cache = CompressionCache(max_bytes=10_000)
    cache.put("k", "compressed <<ccr:0123456789abcdef>>", 0.2, "log")
    assert cache.invalidate("k") is True
    assert cache.invalidate("k") is False
    assert cache.get("k") is None
    assert cache.is_skipped("k") is False
    assert cache.stats["cache_bytes"] == 0


def test_compress_repopulates_ccr_store_after_capacity_eviction():
    import copy
    import re

    from headroom import CompressConfig, compress
    from headroom.cache.backends import InMemoryBackend
    from headroom.cache.compression_store import get_compression_store, reset_compression_store

    def messages(n: int) -> list[dict[str, str]]:
        text = "\n".join(
            f"2026-01-01 12:00:{i % 60:02d} INFO case{n} processed record {i}" for i in range(251)
        )
        return [{"role": "tool", "tool_call_id": f"case-{n}", "content": text}]

    reset_compression_store()
    try:
        store = get_compression_store(max_entries=2, backend=InMemoryBackend())
        config = CompressConfig(
            kompress_model="disabled",
            protect_recent=0,
            min_tokens_to_compress=10,
            compress_system_messages=False,
        )
        originals = [messages(n) for n in range(3)]
        keys = []
        for original in originals:
            result = compress(copy.deepcopy(original), model="gpt-4o", config=config)
            keys.append(re.findall(r"hash=([0-9a-f]{16,64})", result.messages[-1]["content"])[-1])

        assert store.retrieve(keys[0]) is None

        repeat = compress(copy.deepcopy(originals[0]), model="gpt-4o", config=config)
        repeat_key = re.findall(r"hash=([0-9a-f]{16,64})", repeat.messages[-1]["content"])[-1]
        retrieved = store.retrieve(repeat_key)
        assert retrieved is not None
        assert retrieved.original_content == originals[0][-1]["content"]
    finally:
        reset_compression_store()


def test_compress_block_content_repopulates_ccr_store_after_capacity_eviction():
    import copy
    import re

    from headroom import CompressConfig, compress
    from headroom.cache.backends import InMemoryBackend
    from headroom.cache.compression_store import get_compression_store, reset_compression_store

    def messages(n: int) -> list[dict]:
        text = "\n".join(
            f"2026-01-01 12:00:{i % 60:02d} INFO block{n} processed record {i}" for i in range(251)
        )
        return [
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"b-{n}", "content": text}],
            }
        ]

    reset_compression_store()
    try:
        store = get_compression_store(max_entries=2, backend=InMemoryBackend())
        config = CompressConfig(
            kompress_model="disabled",
            protect_recent=0,
            min_tokens_to_compress=10,
            compress_system_messages=False,
        )
        originals = [messages(n) for n in range(3)]
        keys = []
        for original in originals:
            result = compress(copy.deepcopy(original), model="gpt-4o", config=config)
            compressed_text = result.messages[-1]["content"][0]["content"]
            keys.append(re.findall(r"hash=([0-9a-f]{16,64})", compressed_text)[-1])

        assert store.retrieve(keys[0]) is None

        repeat = compress(copy.deepcopy(originals[0]), model="gpt-4o", config=config)
        repeat_text = repeat.messages[-1]["content"][0]["content"]
        repeat_key = re.findall(r"hash=([0-9a-f]{16,64})", repeat_text)[-1]
        retrieved = store.retrieve(repeat_key)
        assert retrieved is not None
        assert retrieved.original_content == originals[0][-1]["content"][0]["content"]
    finally:
        reset_compression_store()


def test_router_invalidates_cached_marker_when_store_cleared():
    from headroom.cache.backends import InMemoryBackend
    from headroom.cache.compression_store import CompressionStore
    from headroom.tokenizer import Tokenizer
    from headroom.tokenizers.estimator import EstimatingTokenCounter

    custom_store = CompressionStore(max_entries=4, backend=InMemoryBackend())
    router = ContentRouter(ContentRouterConfig())
    text = "\n".join(f"2026-01-01 12:00:{i % 60:02d} INFO custom {i}" for i in range(251))
    msgs = [{"role": "tool", "tool_call_id": "t1", "content": text}]

    stored_key = custom_store.store(text, "[compressed]")
    cache_key = router._content_cache_key(text, bias=1.0, context="", gated=True)
    router._cache.put(
        cache_key,
        f"[251 lines compressed. Retrieve more: hash={stored_key}]",
        0.1,
        "log",
        marker_hashes=(stored_key,),
    )
    assert router._cached_markers_retrievable(cache_key, compression_store=custom_store)
    custom_store.clear()
    assert not router._cached_markers_retrievable(cache_key, compression_store=custom_store)
    second = router.apply(
        msgs,
        Tokenizer(EstimatingTokenCounter()),
        compression_store=custom_store,
        min_tokens_to_compress=10,
    )
    assert second.transforms_applied
    # Recompression restored the original in the store the request used, so
    # that is the store the cached result must be probed with: with no store
    # named, the check falls back to the empty process default and the result
    # is dropped as stale by design (#4796).
    assert router._cache.get(cache_key, compression_store=custom_store) is not None


def test_compress_over_capacity_batch_then_repeat_evicted_original():
    import copy
    import re

    from headroom import CompressConfig, compress
    from headroom.cache.backends import InMemoryBackend
    from headroom.cache.compression_store import get_compression_store, reset_compression_store

    def make_msg(n: int) -> dict[str, str]:
        text = "\n".join(
            f"2026-01-01 12:00:{i % 60:02d} INFO batch{n} processed record {i}" for i in range(251)
        )
        return {"role": "tool", "tool_call_id": f"batch-{n}", "content": text}

    reset_compression_store()
    try:
        store = get_compression_store(max_entries=2, backend=InMemoryBackend())
        config = CompressConfig(
            kompress_model="disabled",
            protect_recent=0,
            min_tokens_to_compress=10,
            compress_system_messages=False,
        )
        originals = [make_msg(n) for n in range(3)]
        batch_result = compress(copy.deepcopy(originals), model="gpt-4o", config=config)

        # With max_entries=2 and 3 distinct entries the store cannot keep every
        # original. Evicting one this pass already marked would ship a dead
        # marker, so the store refuses the write and that message stays
        # verbatim; every marker that does go out resolves.
        verbatim = []
        for i, msg in enumerate(batch_result.messages):
            keys = re.findall(r"hash=([0-9a-f]{16,64})", msg["content"])
            if not keys:
                assert msg["content"] == originals[i]["content"]
                verbatim.append(i)
            assert all(store.retrieve(k) is not None for k in keys)
        assert verbatim, "expected the over-capacity write to leave one message verbatim"

        # Repeating that message alone (a new pass, nothing pinned) evicts an
        # older entry and stores this original.
        refused_idx = verbatim[0]
        repeat = compress([copy.deepcopy(originals[refused_idx])], model="gpt-4o", config=config)
        repeat_key = re.findall(r"hash=([0-9a-f]{16,64})", repeat.messages[-1]["content"])[-1]
        retrieved = store.retrieve(repeat_key)
        assert retrieved is not None
        assert retrieved.original_content == originals[refused_idx]["content"]
    finally:
        reset_compression_store()


class TestLockedAtStartup:
    """Another process holds the file when the proxy starts (a rolling deploy):
    the store runs memory-only and opens the file once it is free, instead of
    staying memory-only for the life of the process."""

    @pytest.fixture
    def locked(self, monkeypatch):
        import headroom.cache.result_store as rs

        clock = [1000.0]
        monkeypatch.setattr(rs.time, "monotonic", lambda: clock[0])
        real_open = ResultStore._open
        state = {"failures_left": 0, "calls": 0, "open_seconds": 0}

        def flaky_open(self, *args):
            state["calls"] += 1
            if state["failures_left"]:
                state["failures_left"] -= 1
                clock[0] += state["open_seconds"]  # waited on busy_timeout
                raise sqlite3.OperationalError("locking protocol")
            return real_open(self, *args)

        monkeypatch.setattr(ResultStore, "_open", flaky_open)
        return clock, state

    def test_opens_after_lock_is_released(self, tmp_path, locked, monkeypatch):
        clock, state = locked
        state["failures_left"] = 3
        monkeypatch.setenv("HEADROOM_COMPRESSION_CACHE_PATH", str(tmp_path / "c.db"))
        store = open_result_store(ttl_seconds=600)
        assert store is not None
        store.put("k", "text", 0.5, "s")
        assert store.get("k") is None
        calls = state["calls"]
        for _ in range(50):
            store.get("k")
        assert state["calls"] == calls  # no attempt before the backoff is due
        for _ in range(3):
            clock[0] += 60
            store.get("k")
        store.put("k", "text", 0.5, "s")
        assert store.get("k") == ("text", 0.5, "s")
        assert state["calls"] == 4

    def test_backoff_is_bounded_while_lock_is_held(self, tmp_path, locked):
        import headroom.cache.result_store as rs

        clock, state = locked
        state["failures_left"] = 10**6
        store = ResultStore(tmp_path / "c.db", ttl_seconds=600)
        start = state["calls"]
        for _ in range(600):
            clock[0] += 1
            store.put("k", "text", 0.5, "s")
            assert store.get("k") is None
        attempts = state["calls"] - start
        assert 600 / rs._OPEN_RETRY_MAX <= attempts <= 20

    def test_backoff_runs_from_the_end_of_a_slow_open(self, tmp_path, locked):
        clock, state = locked
        state["failures_left"] = 10**6
        store = ResultStore(tmp_path / "c.db", ttl_seconds=600)  # retry due in 1s
        state["open_seconds"] = 5  # each retry waits out busy_timeout
        clock[0] += 1
        store.get("k")  # fails 5s later; the next one is due 2s after that
        calls = state["calls"]
        clock[0] += 1
        store.get("k")
        assert state["calls"] == calls
        clock[0] += 1
        store.get("k")
        assert state["calls"] == calls + 1

    def test_retry_gives_up_fast_on_a_held_write_lock(self, tmp_path):
        # A real lock: the retry runs inline in a cache lookup, so it must not
        # wait out the full busy_timeout (5s) the way ordinary operations do.
        store = ResultStore(tmp_path / "c.db", ttl_seconds=600)
        store._db.close()
        store._db = None  # down, with a retry due now
        holder = sqlite3.connect(tmp_path / "c.db", isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        try:
            start = time.monotonic()
            assert store.get("k") is None
            store.put("k", "text", 0.5, "s")
            assert time.monotonic() - start < 2
        finally:
            holder.execute("ROLLBACK")
            holder.close()
        store._retry_at = 0.0
        store.put("k", "text", 0.5, "s")
        assert store.get("k") == ("text", 0.5, "s")
        # The short wait covers the open only; operations wait as before.
        assert store._db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000

    def test_non_lock_error_falls_back_to_memory(self, tmp_path, monkeypatch):
        def broken_open(self):
            raise sqlite3.OperationalError("unable to open database file")

        monkeypatch.setattr(ResultStore, "_open", broken_open)
        monkeypatch.setenv("HEADROOM_COMPRESSION_CACHE_PATH", str(tmp_path / "c.db"))
        assert open_result_store(ttl_seconds=600) is None


class TestInvalidationsWhileLocked:
    """A delete the locked file never saw must still apply when the file comes
    back: a result whose CCR marker died, or a router's whole namespace after
    ``clear()``, must not be served from disk afterwards."""

    @staticmethod
    def _seed(path):
        store = ResultStore(path, ttl_seconds=600)
        for key in ("a", "ns:b", "control"):
            store.put(key, f"text-{key}", 0.5, "s")
        store._db.close()

    @staticmethod
    def _hold(path):
        holder = sqlite3.connect(path, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        return holder

    @pytest.fixture
    def fast_lock(self, monkeypatch):
        monkeypatch.setattr(ResultStore._open, "__defaults__", (20,))

    def _locked_store(self, tmp_path):
        path = tmp_path / "c.db"
        self._seed(path)
        holder = self._hold(path)
        store = ResultStore(path, ttl_seconds=600)
        assert store._db is None  # the lock kept the open out
        return path, holder, store

    @staticmethod
    def _release(holder, store):
        holder.execute("ROLLBACK")
        holder.close()
        store._retry_at = 0.0

    def test_delete_and_clear_prefix_during_backoff_apply_after_recovery(self, tmp_path, fast_lock):
        _, holder, store = self._locked_store(tmp_path)
        try:
            store.delete("a")
            store.clear_prefix("ns:")
        finally:
            self._release(holder, store)
        assert store.get("a") is None
        assert store.get("ns:b") is None
        assert store.get("control") == ("text-control", 0.5, "s")

    def test_a_put_during_backoff_never_leaves_the_older_value(self, tmp_path, fast_lock):
        _, holder, store = self._locked_store(tmp_path)
        try:
            store.put("a", "newer", 0.4, "s")  # cannot be written: the row is now stale
        finally:
            self._release(holder, store)
        assert store.get("a") in (None, ("newer", 0.4, "s"))
        assert store.get("control") == ("text-control", 0.5, "s")

    def test_invalidations_are_bounded_and_the_overflow_starts_cold(self, tmp_path, fast_lock):
        import headroom.cache.backends.sqlite as sqlite_mod

        _, holder, store = self._locked_store(tmp_path)
        try:
            for i in range(sqlite_mod.MAX_PENDING_INVALIDATIONS * 3):
                store.delete(f"gone-{i}")
            assert len(store._pending) <= sqlite_mod.MAX_PENDING_INVALIDATIONS
        finally:
            self._release(holder, store)
        # A delete was dropped to stay in bounds, so nothing may be served from the file.
        assert store.get("control") is None

    def test_a_queued_invalidation_does_not_remove_a_row_stored_after_it(self, tmp_path, fast_lock):
        path, holder, store = self._locked_store(tmp_path)
        try:
            store.delete("a")
            store.clear_prefix("ns:")
        finally:
            self._release(holder, store)
        time.sleep(0.02)
        other = ResultStore(path, ttl_seconds=600)  # another worker, before store reopens
        other.put("a", "fresh-a", 0.4, "s")
        other.put("ns:c", "fresh-c", 0.4, "s")
        assert store.get("a") == ("fresh-a", 0.4, "s")
        assert store.get("ns:c") == ("fresh-c", 0.4, "s")
        assert store.get("ns:b") is None
        assert store.get("control") == ("text-control", 0.5, "s")

    def test_without_a_lock_nothing_is_queued(self, tmp_path):
        store = ResultStore(tmp_path / "c.db", ttl_seconds=600)
        store.put("a", "t", 0.5, "s")
        store.delete("a")
        store.clear_prefix("ns:")
        assert not store._pending
        assert store.get("a") is None

    def test_repeated_writes_to_one_key_are_queued_once(self, tmp_path, fast_lock):
        _, holder, store = self._locked_store(tmp_path)
        try:
            for _ in range(10_000):
                store.put("a", "newer", 0.4, "s")
                store.delete("a")
            assert len(store._pending) == 1
        finally:
            self._release(holder, store)
        assert store.get("control") == ("text-control", 0.5, "s")  # not cold: within the bound


class TestDeletesThatTimeOutOnAnOpenFile:
    """Two WAL connections: worker B holds ``BEGIN IMMEDIATE``, so worker A's
    writes time out after 20 ms while its reads still work."""

    @pytest.fixture(autouse=True)
    def short_waits(self, monkeypatch):
        import headroom.cache.result_store as rs

        monkeypatch.setattr(rs, "_RETRY_BUSY_TIMEOUT_MS", 20)

    @staticmethod
    def _workers(tmp_path):
        a, b = ResultStore(tmp_path / "c.db", 600), ResultStore(tmp_path / "c.db", 600)
        for key in ("a", "ns:b", "control"):
            b.put(key, f"text-{key}", 0.5, "s")
        a._db.execute("PRAGMA busy_timeout=20")
        return a, b

    @staticmethod
    def _lock(b):
        b._db.execute("BEGIN IMMEDIATE")

    @staticmethod
    def _release(a, b):
        b._db.execute("ROLLBACK")
        a._pending._retry_at = 0.0  # the backoff slot has come

    def test_the_deletes_are_kept_and_only_their_keys_are_hidden(self, tmp_path):
        a, b = self._workers(tmp_path)
        self._lock(b)
        try:
            a.delete("a")
            a.clear_prefix("ns:")
            assert len(a._pending) == 2
            a._db.execute("PRAGMA busy_timeout=5000")  # as in production
            start = time.monotonic()
            for _ in range(30):
                assert a.get("a") is None
                assert a.get("ns:b") is None
                assert a.get("control") == ("text-control", 0.5, "s")
                assert time.monotonic() - start < 1.5  # no read waits for the delete
        finally:
            self._release(a, b)
        assert a.get("control") == ("text-control", 0.5, "s")  # runs the queued deletes
        assert not a._pending
        assert b.get("a") is None and b.get("ns:b") is None  # gone from the file

    def test_a_row_another_worker_stores_later_is_visible_and_kept(self, tmp_path):
        a, b = self._workers(tmp_path)
        self._lock(b)
        try:
            a.delete("a")
            a.clear_prefix("ns:")
        finally:
            self._release(a, b)
        time.sleep(0.02)
        b.put("a", "fresh-a", 0.4, "s")
        b.put("ns:c", "fresh-c", 0.4, "s")
        assert a.get("a") == ("fresh-a", 0.4, "s")  # the mask compares the row's stamp
        assert a.get("ns:c") == ("fresh-c", 0.4, "s")
        assert a.get("ns:b") is None
        assert not a._pending  # the reads above ran the queued deletes
        assert a.get("a") == ("fresh-a", 0.4, "s") and a.get("ns:c") == ("fresh-c", 0.4, "s")

    def test_a_put_that_times_out_leaves_no_older_value(self, tmp_path):
        a, b = self._workers(tmp_path)
        self._lock(b)
        try:
            a.put("a", "newer", 0.4, "s")  # not written: the row under "a" is stale
            assert a.get("a") is None
            assert a.get("control") == ("text-control", 0.5, "s")
        finally:
            self._release(a, b)
        assert a.get("a") is None
        a.put("a", "newest", 0.4, "s")
        assert a.get("a") == ("newest", 0.4, "s")

    def test_a_touch_does_not_save_a_row_a_queued_delete_will_remove(self, tmp_path):
        a, b = self._workers(tmp_path)
        self._lock(b)
        try:
            a.delete("a")
            a.touch("a")  # would re-stamp the old row as newer than the delete
        finally:
            self._release(a, b)
        assert a.get("a") is None
        assert b.get("a") is None

    def test_a_failed_flush_backs_off(self, tmp_path):
        a, b = self._workers(tmp_path)
        self._lock(b)
        tries = []
        real = a._apply_pending
        a._apply_pending = lambda db: (tries.append(1), real(db))[1]
        try:
            a.delete("a")
            a._pending._retry_at = 0.0  # the slot has come
            for _ in range(5):
                a.get("control")
            assert len(tries) == 1
            assert a._pending._retry_at > time.monotonic()
        finally:
            self._release(a, b)
        assert a.get("a") is None and not a._pending


class TestWriteStamp:
    """A row's ``written`` column says when a value was really written. Refreshes
    never touch it; the mask and the queued DELETE both compare it with the time
    the delete was asked."""

    @pytest.fixture(autouse=True)
    def short_waits(self, monkeypatch):
        import headroom.cache.result_store as rs

        monkeypatch.setattr(rs, "_RETRY_BUSY_TIMEOUT_MS", 20)
        monkeypatch.setattr(ResultStore._open, "__defaults__", (20,))

    @staticmethod
    def _workers(tmp_path, ttl_b=600):
        a, b = ResultStore(tmp_path / "c.db", 600), ResultStore(tmp_path / "c.db", ttl_b)
        b.put("a", "old-a", 0.5, "s")
        a._db.execute("PRAGMA busy_timeout=20")
        return a, b

    @staticmethod
    def _lock(b):
        b._db.execute("BEGIN IMMEDIATE")

    @staticmethod
    def _release(a, b):
        b._db.execute("ROLLBACK")
        a._pending._retry_at = 0.0

    def test_a_refresh_by_another_worker_does_not_save_a_result_a_queued_delete_removes(
        self, tmp_path
    ):
        a, b = self._workers(tmp_path)
        b._db.execute("UPDATE results SET expires = ? WHERE k = 'a'", (time.time() + 10,))
        self._lock(b)
        try:
            a.delete("a")
        finally:
            self._release(a, b)
        assert b.get("a") == ("old-a", 0.5, "s")  # b reads it half expired and refreshes it
        assert b._db.execute("SELECT expires FROM results").fetchone()[0] > time.time() + 500
        assert a.get("a") is None  # the refresh moved expires, not the write stamp
        assert b.get("a") is None  # the delete ran

    def test_a_refresh_does_not_change_the_stamp(self, tmp_path):
        a, _ = self._workers(tmp_path)
        a._db.execute("UPDATE results SET expires = ? WHERE k = 'a'", (time.time() + 10,))
        before = a._db.execute("SELECT written FROM results").fetchone()[0]
        assert before is not None
        a.get("a")
        a.touch("a")
        assert a._db.execute("SELECT written FROM results").fetchone()[0] == before

    def test_a_value_written_after_the_delete_survives_whatever_the_writers_ttl(self, tmp_path):
        a, b = self._workers(tmp_path, ttl_b=5)  # expires sooner than any bound from a's ttl
        self._lock(b)
        try:
            a.delete("a")
        finally:
            self._release(a, b)
        time.sleep(0.02)
        b.put("a", "fresh-a", 0.4, "s")
        assert a.get("a") == ("fresh-a", 0.4, "s")
        assert a.get("a") == ("fresh-a", 0.4, "s")  # and after the delete ran

    def test_a_value_written_at_the_instant_of_the_delete_is_removed_not_served(
        self, tmp_path, monkeypatch
    ):
        import headroom.cache.result_store as rs

        a, b = self._workers(tmp_path)
        monkeypatch.setattr(rs.time, "time", lambda: 5_000_000_000.0)  # frozen clock
        b.put("a", "same-instant", 0.4, "s")
        self._lock(b)
        try:
            a.delete("a")
        finally:
            self._release(a, b)
        assert a.get("a") is None  # a miss, never the value the delete was asked about

    def test_a_clock_that_steps_back_makes_a_newer_value_a_miss_not_a_stale_hit(
        self, tmp_path, monkeypatch
    ):
        import headroom.cache.result_store as rs

        a, b = self._workers(tmp_path)
        real = time.time
        self._lock(b)
        try:
            a.delete("a")
        finally:
            self._release(a, b)
        monkeypatch.setattr(rs.time, "time", lambda: real() - 3600)  # clock stepped back
        b.put("a", "after-step", 0.4, "s")
        assert a.get("a") is None  # stamped before the delete: removed, so only a miss
        assert a.get("control") is None

    def test_rows_without_a_stamp_are_older_than_any_queued_delete(self, tmp_path):
        a, b = self._workers(tmp_path)
        b._db.execute("UPDATE results SET written = NULL")  # what an older version leaves
        self._lock(b)
        try:
            a.delete("a")
            assert a.get("a") is None  # masked
        finally:
            self._release(a, b)
        assert a.get("a") is None
        assert b._db.execute("SELECT count(*) FROM results").fetchone()[0] == 0  # deleted


_OLD_SCHEMA = """
CREATE TABLE results (
    k TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    ratio REAL NOT NULL,
    strategy TEXT NOT NULL,
    expires REAL NOT NULL
);
CREATE INDEX idx_results_expires ON results (expires);
"""
#: The statements a release without the column runs, copied from main.
_OLD_SCHEMA_IF_NOT_EXISTS = _OLD_SCHEMA.replace("TABLE ", "TABLE IF NOT EXISTS ").replace(
    "INDEX ", "INDEX IF NOT EXISTS "
)
_OLD_INSERT = (
    "INSERT OR REPLACE INTO results (k, text, ratio, strategy, expires) VALUES (?, ?, ?, ?, ?)"
)


def _old_file(path, *keys):
    db = sqlite3.connect(path, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(_OLD_SCHEMA)
    for key in keys:
        db.execute(_OLD_INSERT, (key, f"text-{key}", 0.5, "s", time.time() + 600))
    db.close()


def _columns(path):
    db = sqlite3.connect(path)
    try:
        return [r[1] for r in db.execute("PRAGMA table_info(results)")]
    finally:
        db.close()


class TestOpeningAFileWithoutTheColumn:
    @pytest.fixture(autouse=True)
    def short_waits(self, monkeypatch):
        monkeypatch.setattr(ResultStore._open, "__defaults__", (20,))

    def test_the_column_is_added_once_and_the_cache_is_kept(self, tmp_path):
        path = tmp_path / "c.db"
        _old_file(path, "a", "b")
        first = ResultStore(path, 600)
        assert _columns(path).count("written") == 1
        assert first.get("a") == ("text-a", 0.5, "s")
        second = ResultStore(path, 600)  # already migrated: nothing to add
        assert _columns(path).count("written") == 1
        assert second.get("b") == ("text-b", 0.5, "s")

    def test_two_processes_opening_at_once_both_succeed(self, tmp_path):
        code = (
            "import sys, time; from pathlib import Path; "
            "from headroom.cache.result_store import ResultStore; "
            "go = float(sys.argv[2]); time.sleep(max(go - time.time(), 0)); "
            "s = ResultStore(Path(sys.argv[1]), 600); "
            "print('ok' if s.get('a') else 'miss')"
        )
        for round_ in range(4):
            path = tmp_path / f"c{round_}.db"
            _old_file(path, "a")
            go = str(time.time() + 1.5)
            procs = [
                subprocess.Popen(
                    [sys.executable, "-c", code, str(path), go],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(3)
            ]
            outs = [p.communicate(timeout=60) for p in procs]
            assert [p.returncode for p in procs] == [0, 0, 0], outs
            assert [o[0].strip() for o in outs] == ["ok"] * 3, outs
            assert _columns(path).count("written") == 1

    def test_a_process_that_lost_the_race_to_add_it_opens_normally(self, tmp_path, monkeypatch):
        import headroom.cache.result_store as rs

        path = tmp_path / "c.db"
        _old_file(path, "a")
        real_connect = rs.connect_private_sqlite

        class StaleColumns:
            """The other process adds the column after this one looked."""

            def __init__(self, db):
                self._db = db
                self._seen = False

            def execute(self, sql, *args):
                cur = self._db.execute(sql, *args)
                if "table_info" in sql and not self._seen:
                    self._seen = True
                    other = sqlite3.connect(path, isolation_level=None)
                    other.execute("ALTER TABLE results ADD COLUMN written REAL")
                    other.close()
                return cur

            def __getattr__(self, name):
                return getattr(self._db, name)

        monkeypatch.setattr(
            rs, "connect_private_sqlite", lambda *a, **k: StaleColumns(real_connect(*a, **k))
        )
        store = ResultStore(path, 600)
        assert store._db is not None
        assert _columns(path).count("written") == 1
        assert store.get("a") == ("text-a", 0.5, "s")

    def test_a_locked_file_follows_the_retry_path_and_keeps_its_rows(self, tmp_path):
        path = tmp_path / "c.db"
        _old_file(path, "a")
        holder = sqlite3.connect(path, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        store = ResultStore(path, 600)  # must not raise
        assert store._db is None
        assert store.get("a") is None  # a miss while it waits
        holder.execute("ROLLBACK")
        holder.close()
        assert "written" not in _columns(path)  # nothing half-done
        store._retry_at = 0.0
        assert store.get("a") == ("text-a", 0.5, "s")  # the cache survived the migration
        assert _columns(path).count("written") == 1

    def test_an_older_release_keeps_working_on_the_migrated_file(self, tmp_path):
        path = tmp_path / "c.db"
        _old_file(path, "a")
        new = ResultStore(path, 600)
        new.put("n", "text-n", 0.5, "s")
        old = sqlite3.connect(path, isolation_level=None)
        old.execute("PRAGMA busy_timeout=5000")
        old.executescript(_OLD_SCHEMA_IF_NOT_EXISTS)  # what its constructor runs
        old.execute(_OLD_INSERT, ("o", "text-o", 0.5, "s", time.time() + 600))
        old.execute(_OLD_INSERT, ("n", "old-n", 0.5, "s", time.time() + 600))  # replaces the row
        old.execute("UPDATE results SET expires = ? WHERE k = ?", (time.time() + 900, "o"))
        old.execute("DELETE FROM results WHERE expires <= ?", (time.time(),))
        assert new.get("o") == ("text-o", 0.5, "s")
        assert new.get("n") == ("old-n", 0.5, "s")
        assert old.execute("SELECT written FROM results WHERE k = 'o'").fetchone() == (None,)
        old.close()

    def test_rows_an_older_release_wrote_are_masked_and_deleted_by_a_queued_delete(self, tmp_path):
        path = tmp_path / "c.db"
        _old_file(path, "a", "control")
        new = ResultStore(path, 600)
        new._db.execute("PRAGMA busy_timeout=20")
        holder = sqlite3.connect(path, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        try:
            new._retry_at = 0.0
            new.delete("a")
            assert new.get("a") is None
            assert new.get("control") == ("text-control", 0.5, "s")
        finally:
            holder.execute("ROLLBACK")
            holder.close()
            new._pending._retry_at = 0.0
        assert new.get("a") is None
        assert sqlite3.connect(path).execute("SELECT k FROM results").fetchall() == [("control",)]
