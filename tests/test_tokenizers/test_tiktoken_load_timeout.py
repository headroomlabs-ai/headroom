"""tiktoken vocab loading must be bounded (GH #956).

tiktoken downloads its BPE vocab via ``requests.get`` with no timeout, so a
stalled/firewalled connection blocks indefinitely. The proxy calls this lazily
inside a request worker, so the only bound was the 30s compression timeout —
yielding "every request times out, 0 compression". The bounded loader caps the
wait and falls back to estimation instead.
"""

from __future__ import annotations

import time

import pytest

from headroom.tokenizers import tiktoken_counter as tc
from headroom.tokenizers.estimator import EstimatingTokenCounter
from headroom.tokenizers.registry import TokenizerRegistry


@pytest.fixture(autouse=True)
def _reset_encoding_state():
    tc._get_encoding.cache_clear()
    tc._load_failed.clear()
    yield
    tc._get_encoding.cache_clear()
    tc._load_failed.clear()


def _stalled_get_encoding(_name: str):
    # Simulates tiktoken's unbounded network download stalling.
    time.sleep(2.0)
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
