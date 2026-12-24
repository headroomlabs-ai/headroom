import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from headroom.transforms import kompress_remote
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
from headroom.transforms.kompress_compressor import KompressConfig
from headroom.transforms.kompress_remote import RemoteKompressBatch, RemoteKompressCompressor


def sample(i):
    return " ".join(f"example{i}text{j}" for j in range(200))


class Tokenizer:
    def count_text(self, text):
        return len(text.split())


@pytest.mark.parametrize("enabled", [True, False])
def test_router_real_parallel_misses(monkeypatch, enabled):
    monkeypatch.setenv("HEADROOM_KOMPRESS_ENDPOINT", "https://example.test")
    monkeypatch.setenv("HEADROOM_COMPRESS_WORKERS", "2")
    monkeypatch.setenv(
        "HEADROOM_KOMPRESS_ENDPOINT_BATCH_PATH", "/compress_batch" if enabled else ""
    )
    router = ContentRouter(ContentRouterConfig(ccr_inject_marker=False))
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        calls.append((request.url.path, payload["target_ratio"]))
        if "contents" in payload:
            return httpx.Response(
                200, json={"results": [{"compressed": c[:30]} for c in payload["contents"]]}
            )
        return httpx.Response(200, json={"compressed": payload["content"][:30]})

    client = router._get_remote_kompress()
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        msgs = [{"role": "tool", "content": sample(i)} for i in range(2)]
        result = router.apply(
            msgs, Tokenizer(), force_kompress=True, min_tokens_to_compress=10, target_ratio=0.3
        )
        assert [m["content"] for m in result.messages] == [sample(i)[:30] for i in range(2)]
        assert calls == ([("/compress_batch", 0.3)] if enabled else [("/compress", 0.3)] * 2)
    finally:
        client.close()


def paired(handler, ratios=(0.25, 0.25), cap=2, enable_ccr=False):
    client = RemoteKompressCompressor(
        "https://example.test",
        token="test",
        batch_path="/compress_batch",
        config=KompressConfig(enable_ccr=enable_ccr),
        transport=httpx.MockTransport(handler),
    )
    batch = RemoteKompressBatch(2, 2)
    ready = threading.Barrier(2)

    def run(i):
        ready.wait(timeout=2)
        return client.compress(
            sample(i),
            target_ratio=ratios[i],
            _batch=batch,
            _time_budget_cap_seconds=cap,
            ccr_original="original " + sample(i),
            record_toin=False,
        )

    try:
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(run, range(2)))
    finally:
        client.close()


def test_ccr_per_item_and_malformed_sibling(monkeypatch):
    writes = []

    def store(source, compressed, count, **kwargs):
        writes.append((source, compressed, count, kwargs))
        return "deadbeef"

    monkeypatch.setattr(kompress_remote, "store_kompress_in_ccr", store)

    def handler(request):
        assert request.headers["authorization"] == "Bearer test"
        data = json.loads(request.content)
        assert data["target_ratio"] == 0.25
        return httpx.Response(
            200,
            json={
                "results": [
                    {"compressed": "short" if c == sample(0) else None} for c in data["contents"]
                ]
            },
        )

    first, second = paired(handler, enable_ccr=True)
    assert "deadbeef" in first.compressed
    assert first.compressed_tokens < first.original_tokens
    assert second.compressed == sample(1)
    assert writes == [("original " + sample(0), "short", 201, {"record_toin": False})]


def test_mismatched_count_fails_open():
    results = paired(
        lambda request: httpx.Response(200, json={"results": [{"compressed": "wrong"}]})
    )
    assert [r.compressed for r in results] == [sample(0), sample(1)]


def test_distinct_ratios_use_single_contract():
    def handler(request):
        data = json.loads(request.content)
        assert request.url.path == "/compress"
        return httpx.Response(200, json={"compressed": str(data["target_ratio"])})

    assert [r.compressed for r in paired(handler, (0.25, 0.5), cap=None)] == ["0.25", "0.5"]


def test_spent_budget_skips_network():
    results = paired(lambda request: pytest.fail("unexpected POST"), cap=0.001)
    assert [r.compressed for r in results] == [sample(0), sample(1)]


@pytest.mark.parametrize(
    "endpoint,path,expected",
    [
        ("https://example.test/predict?version=1", "", "https://example.test/compress_batch"),
        ("https://example.test/tenant", "/compress", "https://example.test/tenant/compress_batch"),
    ],
)
def test_batch_route(endpoint, path, expected):
    client = RemoteKompressCompressor(endpoint, path=path, batch_path="/compress_batch")
    try:
        assert client._target({"contents": []}) == expected
        assert client._target({"content": ""}) == endpoint + path
    finally:
        client.close()


def test_batch_wall_time_excludes_overlaps_and_idle_gaps(monkeypatch):
    from types import SimpleNamespace

    clock = iter([1.0, 4.0, 5.0, 20.0, 22.0])
    monkeypatch.setattr(kompress_remote, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    batch = RemoteKompressBatch(2, 3)
    batch.start_timer(100)
    batch.start_timer(300)
    assert batch.stop_timer() == (3, 3 / 400)
    assert batch.stop_timer() == (1, 4 / 400)
    batch.start_timer(50)
    assert batch.stop_timer() == (2, 2 / 50)


def test_router_projects_the_next_wave_at_the_batch_throughput(monkeypatch):
    # Four blocks share one 0.34 s POST; a 4x larger fifth block then needs
    # ~0.34 s at that throughput and fits the 1.16 s left of a 1.5 s budget.
    # Charging the whole interval to one block projected 1.36 s and skipped it.
    import time

    from headroom.transforms import content_router

    monkeypatch.setenv("HEADROOM_KOMPRESS_ENDPOINT", "https://example.test")
    monkeypatch.setenv("HEADROOM_KOMPRESS_ENDPOINT_BATCH_PATH", "/compress_batch")
    monkeypatch.setenv("HEADROOM_COMPRESS_WORKERS", "4")
    monkeypatch.setattr(content_router, "_ml_stage_deadline_seconds", lambda: 1.5)
    router = ContentRouter(ContentRouterConfig(ccr_inject_marker=False))
    paths = []

    def handler(request):
        payload = json.loads(request.content)
        paths.append(request.url.path)
        if "contents" in payload:
            time.sleep(0.34)
            return httpx.Response(
                200, json={"results": [{"compressed": c[:30]} for c in payload["contents"]]}
            )
        return httpx.Response(200, json={"compressed": payload["content"][:30]})

    client = router._get_remote_kompress()
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    large = " ".join(sample(i) for i in range(10, 14))
    try:
        msgs = [{"role": "tool", "content": sample(i)} for i in range(4)]
        msgs.append({"role": "tool", "content": large})
        result = router.apply(
            msgs, Tokenizer(), force_kompress=True, min_tokens_to_compress=10, target_ratio=0.3
        )
        assert "/compress_batch" in paths
        assert result.messages[-1]["content"] == large[:30]
    finally:
        client.close()


def test_a_later_group_cannot_outlast_the_active_budget(monkeypatch):
    # One call has run unbilled since t=0 when this one submits at t=0.4 with
    # the 1.0 s the router saw left. The billed budget ends at t=1.0, so the
    # POST gets 0.6 s, not a fresh 1.0 s that would end at t=1.4.
    from types import SimpleNamespace

    now = [0.0]
    monkeypatch.setattr(kompress_remote, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sent = []

    class Client:
        def _target(self, payload):
            return "https://example.test/compress"

        def _post_within(self, payload, left):
            sent.append(left)
            return {"compressed": "x"}

    batch = RemoteKompressBatch(1, 1)
    batch.start_timer(100)
    now[0] = 0.4
    batch.start_timer(100)
    batch.submit(Client(), "text", 0.3, 1.0)

    assert sent == [pytest.approx(0.6)]


def test_a_completion_after_the_budget_snapshot_still_shortens_the_next_post(monkeypatch):
    # B saw 1.0 s left while A was running. A then finishes at t=0.65 and is
    # billed 0.65 s before B starts its timer, so B's POST gets the 0.35 s that
    # is left, not a fresh 1.0 s from its own start.
    from types import SimpleNamespace

    now = [0.0]
    monkeypatch.setattr(kompress_remote, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sent = []
    billed = [0.0]

    class Client:
        def _target(self, payload):
            return "https://example.test/compress"

        def _post_within(self, payload, left):
            sent.append(left)
            return {"compressed": "x"}

    def charge(elapsed, seconds_per_token):
        billed[0] += elapsed

    batch = RemoteKompressBatch(1, 2, budget_left=lambda: 1.0 - billed[0])
    batch.start_timer(100)  # A
    cap = 1.0 - billed[0]  # B's snapshot at t=0.3
    now[0] = 0.65
    batch.stop_timer(charge)  # A completes
    batch.start_timer(100)  # B
    batch.submit(Client(), "text", 0.3, cap)

    assert billed == [pytest.approx(0.65)]
    assert sent == [pytest.approx(0.35)]
