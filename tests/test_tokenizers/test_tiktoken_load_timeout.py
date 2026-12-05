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


def _no_network(*_args, **_kwargs):
    raise AssertionError("tiktoken tried to download a vocabulary")


def _seed_vocab_cache(cache_dir: str, encoding_name: str) -> None:
    """Write the placeholder files tiktoken's cache lookup looks for.

    The names are what ``tiktoken.load.read_file_cached`` computes: sha1 of the
    blob URL. Contents don't matter here — tiktoken's loader is stubbed out, the
    point is only that the file is present, so the load needs no download.
    """
    import hashlib
    import os

    from tiktoken_ext.openai_public import ENCODING_CONSTRUCTORS

    consts = ENCODING_CONSTRUCTORS[encoding_name].__code__.co_consts
    for url in (c for c in consts if isinstance(c, str) and "://" in c):
        with open(os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest()), "wb"):
            pass


def test_offline_warm_cache_loads_without_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A cached vocabulary must stay usable with HEADROOM_OFFLINE=1."""
    import tiktoken

    _seed_vocab_cache(str(tmp_path), "cl100k_base")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    monkeypatch.setattr(tiktoken.load, "read_file", _no_network)

    sentinel = object()
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: sentinel)

    assert tc.load_encoding("cl100k_base") is sentinel


def test_offline_cold_cache_refuses_before_downloading(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """No cached vocabulary + offline: refuse, without ever starting a download."""
    import tiktoken

    from headroom.offline import OfflineEgressBlocked

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))  # empty dir
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    monkeypatch.setattr(tiktoken.load, "read_file", _no_network)

    started: list[str] = []
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: started.append(name) or object())

    with pytest.raises(tc.TiktokenLoadError) as excinfo:
        tc.load_encoding("cl100k_base")

    # Callers fall back on TiktokenLoadError; the air-gap refusal is the cause.
    assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
    assert started == []


def test_offline_disabled_cache_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """TIKTOKEN_CACHE_DIR="" disables caching, so every load is a download."""
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")

    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("o200k_base")


def test_offline_encoding_without_blob_url_is_not_preempted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encodings that load from a local path are never refused (o200k_harmony)."""
    import tiktoken

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    sentinel = object()
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _name: sentinel)

    assert tc.load_encoding("o200k_harmony") is sentinel


def test_registry_falls_back_to_estimator_when_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")

    counter = TokenizerRegistry()._create_tiktoken("gpt-4")
    assert isinstance(counter, EstimatingTokenCounter)


def test_kompress_payload_tokens_falls_back_to_chars_when_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from headroom.transforms import kompress_compressor as kc

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    monkeypatch.setattr(kc, "_payload_encoder", None)

    text = "hello world"
    assert kc.payload_tokens(text) == len(text)
