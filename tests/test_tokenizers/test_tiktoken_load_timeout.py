"""tiktoken vocab loading must be bounded (GH #956).

tiktoken downloads its BPE vocab via ``requests.get`` with no timeout, so a
stalled/firewalled connection blocks indefinitely. The proxy calls this lazily
inside a request worker, so the only bound was the 30s compression timeout —
yielding "every request times out, 0 compression". The bounded loader caps the
wait and falls back to estimation instead.
"""

from __future__ import annotations

import threading
import time

import pytest

from headroom.tokenizers import tiktoken_counter as tc
from headroom.tokenizers.estimator import EstimatingTokenCounter
from headroom.tokenizers.registry import TokenizerRegistry

# Held until a test's teardown, so a timed-out worker does not outlive it.
_stall_release = threading.Event()


def _join_load_workers(timeout: float = 5.0) -> None:
    for thread in threading.enumerate():
        if thread.name.startswith("tiktoken-load-"):
            thread.join(timeout)


@pytest.fixture(autouse=True)
def _reset_encoding_state(monkeypatch: pytest.MonkeyPatch):
    tc._get_encoding.cache_clear()
    tc._load_failed.clear()
    tc._load_succeeded.clear()
    yield
    # A bounded load's worker outlives the caller's timeout. Release and join
    # it before monkeypatch restores the encoder and the reader, so a late
    # worker cannot land on the next test's stubs.
    _stall_release.set()
    _join_load_workers()
    _stall_release.clear()
    tc._get_encoding.cache_clear()
    tc._load_failed.clear()
    tc._load_succeeded.clear()


def _stalled_get_encoding(_name: str):
    # Simulates tiktoken's unbounded network download stalling.
    _stall_release.wait(5)
    return object()


def test_load_encoding_is_bounded_on_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", _stalled_get_encoding)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

    start = time.perf_counter()
    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("stall-enc")
    elapsed = time.perf_counter() - start
    assert elapsed < 1.5, f"load was not bounded (took {elapsed:.2f}s vs the 2s stall)"


def test_failed_encoding_short_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", _stalled_get_encoding)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("stall-enc-2")

    # A second request must fail instantly via the _load_failed short-circuit,
    # not wait out the timeout again (this is what makes it not "every request").
    start = time.perf_counter()
    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("stall-enc-2")
    assert time.perf_counter() - start < 0.1


def test_fast_load_returns_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    sentinel = object()
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: sentinel)
    assert tc.load_encoding("fast-enc") is sentinel


def test_registry_falls_back_to_estimator_on_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    monkeypatch.setattr(tiktoken, "get_encoding", _stalled_get_encoding)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

    counter = TokenizerRegistry()._create_tiktoken("gpt-4")
    assert isinstance(counter, EstimatingTokenCounter)


# --- HEADROOM_OFFLINE: guard the download, not a local vocabulary (GH #4989) ---

CL100K_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
O200K_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"


def _no_network(*_args, **_kwargs):
    raise AssertionError("tiktoken read a vocabulary over the network")


def _downloading_loader(monkeypatch: pytest.MonkeyPatch, encoding_name: str, url: str) -> list:
    """Make tiktoken's loader behave like a cache miss: read the blob over HTTP.

    The list it appends to records whether the original ``read_file`` was ever
    reached, which is what separates "refused before the socket" from "refused
    after opening one".
    """
    import tiktoken

    reached: list = []
    monkeypatch.setattr(
        tiktoken.load, "read_file", lambda path, *a, **k: reached.append(path) or b""
    )
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: tiktoken.load.read_file(url))
    return reached


def test_offline_cached_vocabulary_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """A load that never reads the network must work with HEADROOM_OFFLINE=1."""
    import tiktoken

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    monkeypatch.setattr(tiktoken.load, "read_file", _no_network)

    sentinel = object()
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: sentinel)

    assert tc.load_encoding("cl100k_base") is sentinel


def test_offline_download_is_refused_before_the_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cache miss is refused at read_file, not after a hanging request."""
    from headroom.offline import OfflineEgressBlocked

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    reached = _downloading_loader(monkeypatch, "cl100k_base", CL100K_URL)

    with pytest.raises(tc.TiktokenLoadError) as excinfo:
        tc.load_encoding("cl100k_base")

    # Callers fall back on TiktokenLoadError; the air-gap refusal is the cause.
    assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
    assert reached == []


def test_offline_corrupt_cache_repair_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A hash-mismatched cache file is deleted and re-downloaded: still refused."""
    import os

    from headroom.offline import OfflineEgressBlocked

    corrupt = tmp_path / "cl100k-cache-entry"
    corrupt.write_bytes(b"not the real vocabulary")

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    reached = _downloading_loader(monkeypatch, "cl100k_base", CL100K_URL)

    import tiktoken

    def loader(_name):  # the delete-then-download branch of read_file_cached
        os.remove(corrupt)
        return tiktoken.load.read_file(CL100K_URL)

    monkeypatch.setattr(tiktoken, "get_encoding", loader)

    with pytest.raises(tc.TiktokenLoadError) as excinfo:
        tc.load_encoding("cl100k_base")

    assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
    assert reached == []
    assert not corrupt.exists()


def test_offline_harmony_download_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """o200k_harmony() calls o200k_base(), so it downloads the o200k vocabulary."""
    from headroom.offline import OfflineEgressBlocked

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    reached = _downloading_loader(monkeypatch, "o200k_harmony", O200K_URL)

    with pytest.raises(tc.TiktokenLoadError) as excinfo:
        tc.load_encoding("o200k_harmony")

    assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
    assert reached == []


def test_registry_falls_back_to_estimator_when_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    _downloading_loader(monkeypatch, "cl100k_base", CL100K_URL)

    counter = TokenizerRegistry()._create_tiktoken("gpt-4")
    assert isinstance(counter, EstimatingTokenCounter)


def test_kompress_payload_tokens_falls_back_to_chars_when_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.transforms import kompress_compressor as kc

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    _downloading_loader(monkeypatch, "cl100k_base", CL100K_URL)
    monkeypatch.setattr(kc, "_payload_encoder", None)

    text = "hello world"
    assert kc.payload_tokens(text) == len(text)


def test_kompress_recovers_after_a_late_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """A download that finishes after its timeout must not downgrade Kompress forever."""
    import tiktoken

    from headroom.transforms import kompress_compressor as kc

    calls: list[str] = []

    class _Enc:
        def encode(self, _text, **_kwargs):
            return [1, 2, 3]

    def slow_then_fast(name: str):
        calls.append(name)
        if len(calls) == 1:
            time.sleep(2.0)  # exceeds the bound below, then succeeds
        return _Enc()

    monkeypatch.setattr(tiktoken, "get_encoding", slow_then_fast)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")
    monkeypatch.setattr(kc, "_payload_encoder", None)

    text = "hello world"
    assert kc.payload_tokens(text) == len(text)  # timed out: character counts
    assert kc._payload_encoder is None  # left unset, not latched off

    time.sleep(2.2)  # the late worker lands and un-sticks the fast-fail
    assert kc.payload_tokens(text) == 3  # measured in tokens again


def test_benchmark_reports_no_cases_without_a_reference_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never score character estimates as if they were reference token counts."""
    from headroom.evals import batch_compression_eval as bench

    def unavailable(_name: str):
        raise tc.TiktokenLoadError("reference vocabulary unavailable")

    monkeypatch.setattr(tc, "load_encoding", unavailable)

    result = bench.evaluate_token_counting_accuracy("gpt-4")

    assert result.test_cases == 0
    assert result.results == []
    # The CLI prints this before writing JSON: zero cases must render, not divide.
    summary = result.summary()
    assert "Test cases: 0" in summary
    assert "Unmeasured" in summary


# --- The load bound must not leak into other encodings, the gate, or a next test ---


def test_ready_encoding_does_not_wait_behind_a_stalled_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled download holds its own encoding only, not one that is ready."""
    import tiktoken

    sentinel = object()

    def get_encoding(name: str):
        if name == "stall-concurrent":
            _stall_release.wait(5)
        return sentinel

    monkeypatch.setattr(tiktoken, "get_encoding", get_encoding)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("stall-concurrent")

    start = time.perf_counter()
    assert tc.load_encoding("ready-concurrent") is sentinel
    assert time.perf_counter() - start < 0.5


def test_late_worker_keeps_the_reader_installed_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that lands after its caller returned must not restore its reader."""
    import tiktoken

    # Before the load installs the guard: this is tiktoken's own reader, and the
    # test must put it back, not the wrapper a still-running worker holds.
    original_reader = tiktoken.load.read_file

    def stalled(_name: str):
        _stall_release.wait(5)
        return object()

    monkeypatch.setattr(tiktoken, "get_encoding", stalled)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.1")

    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("stall-reader")

    new_reader = lambda *_args, **_kwargs: b""  # noqa: E731 - a stand-in reader
    try:
        tiktoken.load.read_file = new_reader
        _stall_release.set()
        _join_load_workers()
        assert tiktoken.load.read_file is new_reader
    finally:
        tiktoken.load.read_file = original_reader

    assert tiktoken.load.read_file is original_reader
    assert tc._guard_depth == 0
    assert tc._guard_wrapper is None


def test_marker_gate_measures_both_sides_in_one_unit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A load that lands between the two sides must not mix units."""
    from headroom.transforms import kompress_compressor as kc

    original = "x" * 160
    marked = "y\n[3 words compressed to 1 (from 1 source line). Original content preserved.]"

    class _Enc:
        def encode(self, text: str, **_kwargs):
            return [1] if text == original else [1, 2, 3]

    loads: list[str] = []

    def load(_name: str):
        loads.append(_name)
        if len(loads) == 1:
            raise tc.TiktokenLoadError("slow load")
        return _Enc()

    monkeypatch.setattr(kc, "_payload_encoder", None)
    monkeypatch.setattr(tc, "load_encoding", load)

    # The first load fails transiently: both sides fall back to characters.
    assert kc.payload_token_counts(original, marked) == (len(original), len(marked))
    # Once it is there, both sides are counted in tokens, never one of each.
    assert kc.payload_token_counts(original, marked) == (1, 3)


def test_a_success_landing_at_the_timeout_does_not_latch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker that succeeds around the caller's timeout must not be remembered as failed."""
    import tiktoken

    entered = threading.Event()
    release = threading.Event()

    class _DiscardPauses(set):
        def discard(self, item):
            super().discard(item)
            entered.set()
            release.wait(5)

    monkeypatch.setattr(tc, "_load_failed", _DiscardPauses())
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: object())
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

    # The worker succeeds and is held in its own cleanup while the caller
    # reaches its timeout; the release keeps the test from hanging on the
    # shared bookkeeping.
    timer = threading.Timer(0.5, release.set)
    timer.start()
    try:
        with pytest.raises(tc.TiktokenLoadError):
            tc.load_encoding("success-at-timeout")
    finally:
        timer.cancel()

    assert entered.wait(5)
    _join_load_workers()

    assert tc.load_encoding("success-at-timeout") is not None
