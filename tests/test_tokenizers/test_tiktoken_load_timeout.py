"""tiktoken vocab loading must be bounded (GH #956).

tiktoken downloads its BPE vocab via ``requests.get`` with no timeout, so a
stalled/firewalled connection blocks indefinitely. The proxy calls this lazily
inside a request worker, so the only bound was the 30s compression timeout —
yielding "every request times out, 0 compression". The bounded loader caps the
wait and falls back to estimation instead.

The load runs in a dedicated ``python -m headroom.tokenizers._tiktoken_worker``
subprocess (never ``multiprocessing`` spawn, which re-imports the caller's
script), transfers plain encoding data (never an ``Encoding``, which pickles as
its registry name and re-downloads in the parent), and backs off per encoding
after a timeout.

Real-vocabulary (network) cases
-------------------------------
Every case that touches the real cl100k_base vocabulary is marked ``network``
and excluded from the default run (``pyproject.toml``:
``-m 'not live and not network'``), so a plain ``pytest`` never reaches the CDN:
the warm-memory, warm-disk, payload and accuracy warm-cache cases, the two
recovery cases, ``test_online_corrupt_cache_repairs`` and
``test_disk_load_miss_retryable_offline``. Cases that need the real vocabulary
copy it out of a pre-populated cache first (``_warm_cl100k_cache``, verifying
each candidate's SHA-256 so a corrupt root cannot shadow a valid one) and mutate
only that scratch copy, so the seeded cache is never modified. The default run
still covers a successful warm-disk load: the real worker builds a deterministic
local vocabulary fixture (one token per byte), no CDN.

Seed the cache once on a machine with egress, then run the network cases with
the CDN unreachable:

    # Seed once:
    TIKTOKEN_CACHE_DIR=$HOME/.cache/tiktoken python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

    # Network cases against that cache (the repair case needs a real download):
    TIKTOKEN_CACHE_DIR=$HOME/.cache/tiktoken pytest tests/test_tokenizers/test_tiktoken_load_timeout.py -m network -k "not online_corrupt_cache_repairs"

Observed on Python 3.13.5 / tiktoken 0.12.0, CDN reachable:
    8 passed                    # -m network, seeded cache
    23 passed, 8 deselected     # default marker set
Observed with the cache seeded and every egress failing (``HTTPS_PROXY``
pointed at a dead port, so a download attempt in the parent or any worker child
errors out):
    7 passed                    # -m network -k "not online_corrupt_cache_repairs"
    23 passed, 8 deselected     # default set, also under HEADROOM_OFFLINE=1
Exclusion: ``test_online_corrupt_cache_repairs`` cannot be satisfied from a
pre-populated cache, because repairing a corrupt entry means downloading a fresh
copy. It is the one network case that needs real egress.
"""

from __future__ import annotations

import os
import pathlib
import pickle
import sys
import tempfile
import time
from unittest.mock import patch

import pytest

from headroom.tokenizers import tiktoken_counter as tc
from headroom.tokenizers._tiktoken_worker import _ENCODING_HASHES, _encoding_payload
from headroom.tokenizers.estimator import EstimatingTokenCounter
from headroom.tokenizers.registry import TokenizerRegistry

# Held directly: a test that swaps tc._get_encoding must not break teardown.
_CACHED_GET_ENCODING = tc._get_encoding


@pytest.fixture(autouse=True)
def _reset_encoding_state():
    import tiktoken

    def reset() -> None:
        _CACHED_GET_ENCODING.cache_clear()
        tc._cooldown_until.clear()
        tiktoken.registry.ENCODINGS.clear()
        # A counter cached by an earlier test would answer instead of load_encoding.
        TokenizerRegistry.clear_cache()

    reset()
    yield
    reset()


def _synthetic_payload(encoding_name: str) -> dict:
    """Payload for a real, tiny encoding - no network, no disk."""
    import tiktoken

    enc = tiktoken.Encoding(
        name=encoding_name,
        pat_str=r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
        mergeable_ranks={bytes([b]): b for b in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )
    return {"status": "ok", **_encoding_payload(enc)}


def _stub_worker(monkeypatch: pytest.MonkeyPatch, payload: dict, delay: float = 0.0) -> None:
    """Point the loader at a subprocess that writes ``payload`` after ``delay``."""
    script = (
        "import pickle,sys,time;"
        f"time.sleep({delay!r});"
        "pickle.dump(pickle.loads(bytes.fromhex(sys.argv[1])), open(sys.argv[2],'wb'))"
    )
    blob = pickle.dumps(payload).hex()
    monkeypatch.setattr(
        tc, "_worker_cmd", lambda mode, name, out: [sys.executable, "-c", script, blob, out]
    )


def _sleep_cmd(mode: str, name: str, out: str) -> list[str]:
    return [sys.executable, "-c", "import time;time.sleep(30)"]


def _stub_stalled_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the loader at a child that never finishes."""
    monkeypatch.setattr(tc, "_worker_cmd", _sleep_cmd)


def _stub_worker_exiting(monkeypatch: pytest.MonkeyPatch, code: int = 3) -> None:
    monkeypatch.setattr(
        tc, "_worker_cmd", lambda mode, name, out: [sys.executable, "-c", f"sys.exit({code})"]
    )


def _real_worker_with_vocab_hash(monkeypatch: pytest.MonkeyPatch, digest: str) -> None:
    """Run the real worker, expecting ``digest`` for cl100k_base instead of the CDN file's.

    Lets a fixture vocabulary live on disk so the worker's hash check, disk read and
    rebuild all run for real, with no network.
    """
    script = (
        "import sys;"
        "from headroom.tokenizers import _tiktoken_worker as w;"
        f"w._ENCODING_HASHES['cl100k_base'] = {digest!r};"
        "sys.exit(w.main(['cache', 'cl100k_base', sys.argv[1]]))"
    )
    monkeypatch.setattr(
        tc, "_worker_cmd", lambda mode, name, out: [sys.executable, "-c", script, out]
    )


_CL100K_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"


def _tiny_cl100k_vocab() -> bytes:
    """A valid .tiktoken file: one token per byte, so "hello world" is its 11 bytes."""
    import base64

    return b"".join(
        base64.b64encode(bytes([b])) + b" " + str(b).encode() + b"\n" for b in range(256)
    )


def _warm_cl100k_cache(cache_dir, monkeypatch: pytest.MonkeyPatch):
    """Seed ``cache_dir`` with a real cl100k_base vocab for a recovery test.

    Prefers a pre-populated cache (ambient ``TIKTOKEN_CACHE_DIR`` /
    ``DATA_GYM_CACHE_DIR`` / the default ``data-gym-cache``) so the documented
    "pre-populate TIKTOKEN_CACHE_DIR" setup runs with no CDN; only a cold cache
    reaches the CDN, and it lands the vocab in ``cache_dir`` so the test mutates
    its own copy, never the real cache. Returns ``(cache_path, saved_bytes)``.
    """
    import hashlib

    import tiktoken

    key = hashlib.sha1(_CL100K_URL.encode()).hexdigest()
    expected = _ENCODING_HASHES["cl100k_base"]
    cache_dir = pathlib.Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / key

    roots = [
        pathlib.Path(os.environ[v])
        for v in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR")
        if os.environ.get(v)
    ]
    roots.append(pathlib.Path(tempfile.gettempdir()) / "data-gym-cache")

    for root in roots:
        src = root / key
        if not src.is_file():
            continue
        data = src.read_bytes()
        # A corrupt entry in an earlier root must not shadow a valid one later.
        if hashlib.sha256(data).hexdigest() != expected:
            continue
        cache_path.write_bytes(data)
        break
    else:
        # No pre-populated copy: download the real vocab into the scratch dir.
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_dir))
        tiktoken.get_encoding("cl100k_base")

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_dir))
    return cache_path, cache_path.read_bytes()


def test_warm_cache_skips_a_corrupt_root_for_a_valid_one(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt entry in an earlier cache root must not shadow a valid one later."""
    import hashlib

    import tiktoken

    vocab = _tiny_cl100k_vocab()
    monkeypatch.setitem(_ENCODING_HASHES, "cl100k_base", hashlib.sha256(vocab).hexdigest())
    key = hashlib.sha1(_CL100K_URL.encode()).hexdigest()

    corrupt, valid = tmp_path / "corrupt", tmp_path / "valid"
    for root, data in ((corrupt, b"corrupt"), (valid, vocab)):
        root.mkdir()
        (root / key).write_bytes(data)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(corrupt))
    monkeypatch.setenv("DATA_GYM_CACHE_DIR", str(valid))
    # Reaching the download fallback would need the CDN; fail loudly instead.
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: pytest.fail("downloaded"))

    cache_path, saved = _warm_cl100k_cache(tmp_path / "scratch", monkeypatch)

    assert saved == vocab
    assert cache_path.read_bytes() == vocab


def test_load_encoding_is_bounded_on_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled child is killed at the deadline, and the encoding backs off."""
    _stub_stalled_worker(monkeypatch)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

    start = time.perf_counter()
    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("stall-enc")
    elapsed = time.perf_counter() - start

    assert elapsed < 1.5, f"load was not bounded (took {elapsed:.2f}s vs the 30s stall)"
    assert tc._cooldown_until["stall-enc"] > time.monotonic()


def test_dead_worker_is_reported_without_waiting_out_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child that exits immediately must not cost the full 10s budget."""
    _stub_worker_exiting(monkeypatch)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "5")

    start = time.perf_counter()
    with pytest.raises(tc.TiktokenLoadError, match="failed to load from local cache"):
        tc.load_encoding("dead-enc")
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0, f"dead child cost {elapsed:.2f}s of the 5s deadline"


def test_repeated_stall_does_not_wait_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second model sharing the stalled vocab fails fast instead of re-waiting."""
    _stub_stalled_worker(monkeypatch)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("shared-enc")

    start = time.perf_counter()
    with pytest.raises(tc.TiktokenLoadError, match="retrying after cooldown"):
        tc.load_encoding("shared-enc")
    assert time.perf_counter() - start < 0.1


def test_failed_encoding_allows_retry_after_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient timeout must not block the encoding forever."""
    import tiktoken

    monkeypatch.setattr(tc, "_COOLDOWN_SECONDS", 0.05)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")
    _stub_stalled_worker(monkeypatch)
    with pytest.raises(tc.TiktokenLoadError):
        tc.load_encoding("retry-enc")

    time.sleep(0.1)  # let the cooldown expire
    _stub_worker(monkeypatch, _synthetic_payload("retry-enc"))
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "5")

    enc = tc.load_encoding("retry-enc")
    assert isinstance(enc, tiktoken.Encoding)
    assert "retry-enc" not in tc._cooldown_until


def test_worker_deadline_bounds_real_disk_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real worker's file read is inside the deadline (not just its cache check)."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("needs FIFOs")

    import hashlib

    with tempfile.TemporaryDirectory() as cache_dir:
        url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
        # A FIFO opens but never yields bytes: a genuine stalled disk read.
        os.mkfifo(os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest()))

        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", cache_dir)
        monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.3")

        start = time.perf_counter()
        with pytest.raises(tc.TiktokenLoadError, match="cache timed out"):
            tc.load_encoding("cl100k_base")
        assert time.perf_counter() - start < 2.0


def test_unguarded_client_script_is_not_reexecuted(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading must not re-run the caller's script (spawn did)."""
    marker = tmp_path / "runs.txt"
    script = tmp_path / "client.py"
    script.write_text(
        f"open({str(marker)!r}, 'a').write('run\\n')\n"
        "from headroom.tokenizers.tiktoken_counter import TiktokenLoadError, load_encoding\n"
        "try:\n"
        "    load_encoding('cl100k_base')\n"
        "except TiktokenLoadError:\n"
        "    pass\n"
    )
    env = tc._worker_env()
    env.update(
        {
            "HEADROOM_OFFLINE": "1",
            "HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS": "5",
            "TIKTOKEN_CACHE_DIR": str(tmp_path / "cache"),
        }
    )
    import subprocess

    subprocess.run([sys.executable, str(script)], env=env, cwd=tmp_path, timeout=60, check=True)

    assert marker.read_text().count("run") == 1, "loader re-executed the client script"


def test_payload_rebuild_does_not_touch_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker result must be rebuilt from data - never reloaded by name.

    tiktoken pickles a *registered* Encoding as its name, and unpickling calls
    ``tiktoken.registry.get_encoding`` in the parent: an unbounded, un-deadlined
    vocabulary download after the child already succeeded.
    """
    import tiktoken

    _stub_worker(monkeypatch, _synthetic_payload("synthetic-enc"))

    def _must_not_load(*args, **kwargs):
        raise AssertionError("parent re-loaded the vocabulary instead of using the payload")

    monkeypatch.setattr(tiktoken, "get_encoding", _must_not_load)
    monkeypatch.setattr(tiktoken.registry, "get_encoding", _must_not_load)

    enc = tc.load_encoding("synthetic-enc")
    assert enc.encode("hi") == [ord("h"), ord("i")]


def test_fast_load_returns_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    import tiktoken

    sentinel = object()
    tiktoken.registry.ENCODINGS["fast-enc"] = sentinel
    tc._get_encoding.cache_clear()

    assert tc.load_encoding("fast-enc") is sentinel


def test_registry_falls_back_to_estimator_on_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as cache_dir:
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", cache_dir)
        _stub_stalled_worker(monkeypatch)
        monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "0.2")

        counter = TokenizerRegistry()._create_tiktoken("gpt-4")
        assert isinstance(counter, EstimatingTokenCounter)
        assert counter._provisional is True


def test_estimator_is_not_cached_so_model_can_recover(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provisional estimator must be re-resolved, not pinned in the registry."""
    calls: list[str] = []

    def _fails(name: str):
        calls.append(name)
        raise tc.TiktokenLoadError("vocab unavailable")

    monkeypatch.setattr(tc, "load_encoding", _fails)

    first = TokenizerRegistry.get("gpt-4o")
    second = TokenizerRegistry.get("gpt-4o")

    assert isinstance(first, EstimatingTokenCounter)
    assert isinstance(second, EstimatingTokenCounter)
    assert len(calls) == 2, "estimator was cached; the model can never recover"


def test_offline_miss_cools_down_instead_of_spawning_each_call(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A miss costs one subprocess, not one per request."""
    marker = tmp_path / "spawns.txt"
    blob = pickle.dumps({"status": "not_cached"}).hex()
    script = (
        "import pickle,sys;"
        f"open({str(marker)!r}, 'a').write('x');"
        "pickle.dump(pickle.loads(bytes.fromhex(sys.argv[1])), open(sys.argv[2], 'wb'))"
    )
    monkeypatch.setattr(
        tc,
        "_worker_cmd",
        lambda mode, name, out: [sys.executable, "-c", script, blob, out],
    )
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "cache"))

    for _ in range(3):
        with pytest.raises(tc.TiktokenLoadError):
            tc.load_encoding("cl100k_base")

    assert marker.read_text() == "x", "a request loop spawned a child per call"


def test_successful_reconstruction_is_retained_past_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rebuild that completes is kept, not discarded as a late fallback.

    The timeout bounds the child wait and the payload transfer; the native
    reconstruction from the transferred dict is a fast in-memory step, so once it
    starts its result is returned even if it ran past the budget (a documented
    narrower guarantee). The old install-then-raise left the encoder registered
    while the caller got a fallback -- which is what let a mid-pair load mix
    counting units.
    """
    import tiktoken

    payload = _synthetic_payload("slow-enc")
    _stub_worker(monkeypatch, payload)  # child answers instantly
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "1.0")

    real_encoding = tiktoken.Encoding

    def _slow_constructor(*args, **kwargs):
        time.sleep(1.5)
        return real_encoding(*args, **kwargs)

    monkeypatch.setattr(tiktoken, "Encoding", _slow_constructor)

    start = time.perf_counter()
    enc = tc.load_encoding("slow-enc")
    assert isinstance(enc, real_encoding)
    assert enc.encode("hi") == [ord("h"), ord("i")]
    assert time.perf_counter() - start >= 1.5  # it really did rebuild, slowly
    assert "slow-enc" in tiktoken.registry.ENCODINGS  # and the rebuild was retained


def test_online_download_times_out_with_empty_cache_dir(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No disk cache at all: the download phase is the try that has to be bounded."""
    modes = tmp_path / "modes.txt"
    script = (
        "import pickle,sys,time;"
        f"open({str(modes)!r}, 'a').write(sys.argv[1] + chr(10));"
        "time.sleep(30) if sys.argv[1] == 'download' else None;"
        "pickle.dump({'status': 'not_cached'}, open(sys.argv[3], 'wb'))"
    )
    monkeypatch.setattr(
        tc,
        "_worker_cmd",
        lambda mode, name, out: [sys.executable, "-c", script, mode, name, out],
    )
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "1.0")

    start = time.perf_counter()
    with pytest.raises(tc.TiktokenLoadError, match="download timed out"):
        tc.load_encoding("cl100k_base")
    assert time.perf_counter() - start < 2.5
    assert modes.read_text().split() == ["cache", "download"], "did not take the download path"
    assert tc._cooldown_until["cl100k_base"] > time.monotonic()

    with pytest.raises(tc.TiktokenLoadError, match="retrying after cooldown"):
        tc.load_encoding("cl100k_base")
    assert modes.read_text().split() == ["cache", "download"], "cooldown did not stop a third child"


def test_worker_boundary_reports_offline_refusal(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The child must not degrade an air-gap refusal into a generic load error."""
    import subprocess

    out = tmp_path / "out.pickle"
    env = tc._worker_env()
    env["HEADROOM_OFFLINE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "headroom.tokenizers._tiktoken_worker",
            "download",
            "cl100k_base",
            str(out),
        ],
        env=env,
        timeout=60,
        check=False,
    )

    assert proc.returncode != 0
    assert pickle.loads(out.read_bytes())["status"] == "offline_blocked"


def test_claude_fallback_is_provisional_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude's estimator must not outlive the vocabulary's availability."""
    import tiktoken

    from headroom.tokenizers.tiktoken_counter import TiktokenCounter

    payload = _synthetic_payload("o200k_base")
    real_encoding = tiktoken.Encoding(
        name=payload["name"],
        pat_str=payload["pat_str"],
        mergeable_ranks=payload["mergeable_ranks"],
        special_tokens=payload["special_tokens"],
    )
    state = {"loaded": False}

    def fake_load(name: str):
        if not state["loaded"]:
            raise tc.TiktokenLoadError("vocab stalled")
        return real_encoding

    monkeypatch.setattr(tc, "load_encoding", fake_load)
    monkeypatch.setattr(tc, "_get_encoding", fake_load)  # TiktokenCounter loads through this

    assert isinstance(TokenizerRegistry.get("claude-3-5-sonnet"), EstimatingTokenCounter)

    state["loaded"] = True
    assert isinstance(TokenizerRegistry.get("gpt-4o"), TiktokenCounter)  # vocab recovered

    recovered = TokenizerRegistry.get("claude-3-5-sonnet")
    assert isinstance(recovered, TiktokenCounter), "Claude kept the estimator after recovery"


def test_parent_propagates_the_worker_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A download that hits the air-gap reaches the caller as a refusal.

    The offline policy lives in the worker's *download* branch (a cache probe
    never attempts egress), so stub the cache as a miss and the download as
    refused to exercise the parent's download handler.
    """
    from headroom.offline import OfflineEgressBlocked

    script = (
        "import pickle,sys;"
        "kind='not_cached' if sys.argv[1]=='cache' else 'offline_blocked';"
        "pickle.dump({'status': kind}, open(sys.argv[3],'wb'))"
    )
    monkeypatch.setattr(
        tc, "_worker_cmd", lambda mode, name, out: [sys.executable, "-c", script, mode, name, out]
    )
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)

    with pytest.raises(OfflineEgressBlocked):
        tc.load_encoding("cl100k_base")


@pytest.mark.network
def test_offline_warm_cache_works_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Warm cache: encoding already in memory should work offline."""
    import tiktoken

    tiktoken.get_encoding("cl100k_base")
    assert "cl100k_base" in tiktoken.registry.ENCODINGS
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")

    counter = TokenizerRegistry()._create_tiktoken("gpt-4")
    assert not isinstance(counter, EstimatingTokenCounter)
    assert counter.encoding is not None


@pytest.mark.network
def test_offline_warm_disk_cache_works_without_network(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm cache on disk: the real worker loads it offline with no network."""
    import tiktoken

    _warm_cl100k_cache(tmp_path / "cache", monkeypatch)
    tc._get_encoding.cache_clear()
    tiktoken.registry.ENCODINGS.clear()
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")

    counter = TokenizerRegistry()._create_tiktoken("gpt-4")
    assert not isinstance(counter, EstimatingTokenCounter)
    assert counter.encoding.encode("hello world") == [15339, 1917]


def test_real_worker_loads_disk_cache_without_network(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default-suite warm-disk coverage: the real worker builds a local vocabulary.

    The fixture is a tiny valid .tiktoken file (one token per byte); the child's
    expected hash is set to that file so the worker's hash check, disk read,
    rebuild and payload transfer all run for real, with no CDN.
    """
    import hashlib

    vocab = _tiny_cl100k_vocab()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / hashlib.sha1(_CL100K_URL.encode()).hexdigest()).write_bytes(vocab)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")  # any egress attempt fails the test
    _real_worker_with_vocab_hash(monkeypatch, hashlib.sha256(vocab).hexdigest())

    counter = TokenizerRegistry()._create_tiktoken("gpt-4")

    assert not isinstance(counter, EstimatingTokenCounter)
    # One token per byte, so the IDs are the 11 byte values of "hello world".
    assert counter.encoding.encode("hello world") == list(b"hello world")


def test_offline_cold_cache_refuses_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cold cache + offline: no download, fall back to estimation."""
    import tiktoken

    tc._get_encoding.cache_clear()
    tiktoken.registry.ENCODINGS.clear()

    with tempfile.TemporaryDirectory() as cache_dir:
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", cache_dir)
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")

        counter = TokenizerRegistry()._create_tiktoken("gpt-4")
        assert isinstance(counter, EstimatingTokenCounter)


def test_offline_invalid_cache_entry_no_network_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid cache entry (hash mismatch) fails fast without any network call."""
    import hashlib

    import tiktoken

    tc._get_encoding.cache_clear()
    tiktoken.registry.ENCODINGS.clear()

    with tempfile.TemporaryDirectory() as cache_dir:
        url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
        with open(os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest()), "wb") as f:
            f.write(b"invalid tiktoken data")

        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", cache_dir)
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")

        with patch("requests.get") as mock_get:
            with pytest.raises(tc.TiktokenLoadError):
                tc.load_encoding("cl100k_base")
            assert not mock_get.called, "requests.get should not be called for invalid cache"


@pytest.mark.network
def test_offline_warm_cache_payload_tokens_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """Warm cache + offline: payload_tokens works without network."""
    import tiktoken

    from headroom.transforms.kompress_compressor import payload_tokens

    tiktoken.get_encoding("cl100k_base")
    assert "cl100k_base" in tiktoken.registry.ENCODINGS
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")

    tc._get_encoding.cache_clear()

    with patch("requests.get") as mock_get:
        assert payload_tokens("hello world") == 2
        assert not mock_get.called


@pytest.mark.network
def test_payload_tokens_recovers_with_real_cache(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A load miss must not pin Kompress to characters; recovery uses the real cache.

    Distinct units: "hello world" is 11 characters but 2 cl100k tokens, so the
    two counts cannot be confused. The vocabulary is a real .tiktoken file on
    disk, not a stub encoder.

    Requires network: the vocab is copied from a pre-populated cache, or the
    real cl100k_base is fetched from the CDN into a scratch ``TIKTOKEN_CACHE_DIR``
    on a cold cache. Marked ``network`` and excluded from the default run; see the
    module's integration setup section.
    """
    import tiktoken

    from headroom.transforms import kompress_compressor as kc

    # Warm a real vocab into a scratch cache dir, then drop it from memory/disk.
    cache_path, saved = _warm_cl100k_cache(tmp_path / "cache", monkeypatch)
    cache_path.unlink()
    tiktoken.registry.ENCODINGS.clear()
    tc._get_encoding.cache_clear()
    tc._cooldown_until.clear()
    kc._payload_encoder = None

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    # Miss: no cache, offline -> 11 characters, not 2 tokens; and not pinned.
    assert kc.payload_tokens("hello world") == 11
    assert kc._payload_encoder is None

    # Vocabulary lands on disk; the miss cooldown expires.
    cache_path.write_bytes(saved)
    tc._cooldown_until.clear()
    tiktoken.registry.ENCODINGS.clear()
    tc._get_encoding.cache_clear()
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)

    # Real encoder now resolves from disk: 2 tokens, distinct from 11 characters.
    assert kc.payload_tokens("hello world") == 2
    assert kc._payload_encoder is not None


def test_payload_tokens_pair_resolves_one_unit_so_fallback_cannot_show_saving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pair resolves the encoder once, so a mid-pair transition can't mix units.

    Reproduces the owner's probe: an original of 600 characters (~100 tokens)
    against a 636-character (~106-token) candidate must never read as 600 -> 106.
    A second resolution -- the bug -- would succeed here and count the candidate
    in tokens while the original stayed in characters.
    """
    from headroom.tokenizers import tiktoken_counter as tc
    from headroom.transforms import kompress_compressor as kc

    original, candidate = "a" * 600, "b" * 636
    calls: list[str] = []

    class _SixCharsPerToken:
        def encode(self, text, disallowed_special=()):
            return [0] * (len(text) // 6)

    def fake_load(name: str):
        calls.append(name)
        if len(calls) == 1:  # fails once, as in the probe
            raise tc.TiktokenLoadError("vocab missing")
        return _SixCharsPerToken()

    monkeypatch.setattr(kc, "_payload_encoder", None)
    monkeypatch.setattr(tc, "load_encoding", fake_load)

    # One resolution, so both counts are characters: 636 >= 600, no apparent saving.
    assert kc.payload_tokens_pair(original, candidate) == (600, 636)
    assert len(calls) == 1  # resolved once for the pair, not once per text

    # With an encoder both are tokens in one unit: 100 vs 106, still no saving.
    monkeypatch.setattr(kc, "_payload_encoder", _SixCharsPerToken())
    assert kc.payload_tokens_pair(original, candidate) == (100, 106)


@pytest.mark.network
def test_download_failure_does_not_block_disk_probe(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A download error backs off the network retry, not the local-cache probe.

    After a miss + an ordinary download error the cooldown is armed, but a
    vocabulary that reaches disk must still be found once it expires: a recovery
    through the cache must not need a process restart, and the error must not be
    remembered for the life of the process.

    Requires network: the vocab is copied from a pre-populated cache, or the
    real cl100k_base is fetched from the CDN into a scratch ``TIKTOKEN_CACHE_DIR``
    on a cold cache. Marked ``network`` and excluded from the default run; see the
    module's integration setup section.
    """
    import tiktoken

    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)

    # A real vocab for the recovery half; keep its bytes, then clear disk + memory.
    cache_path, saved = _warm_cl100k_cache(tmp_path / "cache", monkeypatch)
    cache_path.unlink()
    tiktoken.registry.ENCODINGS.clear()
    tc._get_encoding.cache_clear()
    tc._cooldown_until.clear()

    # Miss on cache, ordinary error on download (connection reset, not a timeout).
    def fake_run(mode, name, deadline):
        return (
            {"status": "not_cached"}
            if mode == "cache"
            else {"status": "error", "error": "connection reset"}
        )

    orig_run = tc._run_worker
    monkeypatch.setattr(tc, "_run_worker", fake_run)
    with pytest.raises(tc.TiktokenLoadError, match="download failed"):
        tc.load_encoding("cl100k_base")
    assert tc._cooldown_until["cl100k_base"] > time.monotonic()

    # The vocabulary arrives on disk; the miss cooldown expires.
    cache_path.write_bytes(saved)
    tc._cooldown_until.clear()
    tc._get_encoding.cache_clear()
    tc._run_worker = orig_run  # real worker: a real disk probe now

    enc = tc.load_encoding("cl100k_base")
    assert isinstance(enc, tiktoken.Encoding)
    assert enc.encode("hello world") == [15339, 1917]


def test_download_failure_is_retryable_after_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient download error backs off, then a later window retries and loads.

    TIKTOKEN_CACHE_DIR='' in online mode: the cache worker reports a miss and the
    first download fails with a connection reset. The failure used to be kept for
    the life of the process, so every later call raised without reaching the
    network and the encoding never loaded; it must back off instead and succeed
    once the network recovers.
    """
    import tiktoken

    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    monkeypatch.setattr(tc, "_COOLDOWN_SECONDS", 0.05)

    modes: list[str] = []
    downloads: list[str] = []

    def fake_run(mode: str, name: str, deadline: float) -> dict:
        modes.append(mode)
        if mode == "cache":
            return {"status": "not_cached"}
        downloads.append(name)
        if len(downloads) == 1:
            return {"status": "error", "error": "connection reset"}
        return _synthetic_payload(name)

    monkeypatch.setattr(tc, "_run_worker", fake_run)

    with pytest.raises(tc.TiktokenLoadError, match="download failed"):
        tc.load_encoding("cl100k_base")
    assert modes == ["cache", "download"]

    # Inside the backoff window the call fails fast, without another child.
    with pytest.raises(tc.TiktokenLoadError, match="retrying after cooldown"):
        tc.load_encoding("cl100k_base")
    assert modes == ["cache", "download"], "the backoff spawned another child"

    # The next window probes disk first and retries the download, which now works.
    time.sleep(0.06)
    enc = tc.load_encoding("cl100k_base")
    assert isinstance(enc, tiktoken.Encoding)
    assert enc.name == "cl100k_base"
    assert modes == ["cache", "download", "cache", "download"]
    assert len(downloads) == 2


def test_corrupt_cache_repair_failure_backs_off_then_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed corrupt-cache repair backs off, and a later valid cache recovers.

    cache -> invalid_cache, download -> ordinary error. The first call takes both
    paths and arms the cooldown; further calls within the cooldown fail fast (no
    child spawned), and once a valid cache is available the encoding loads. Fully
    stubbed on ``_run_worker``: no CDN download.
    """
    import tiktoken

    # Select online mode explicitly: the invalid_cache repair must attempt the
    # (stubbed) download regardless of any ambient HEADROOM_OFFLINE=1 test run.
    monkeypatch.setattr(tc, "is_offline", lambda: False)

    modes: list[str] = []

    def fake_run(mode: str, name: str, deadline: float) -> dict:
        modes.append(mode)
        return (
            {"status": "invalid_cache"}
            if mode == "cache"
            else {
                "status": "error",
                "error": "connection reset",
            }
        )

    monkeypatch.setattr(tc, "_run_worker", fake_run)

    # First call: the cache probe finds the corrupt entry, the online repair errors.
    with pytest.raises(tc.TiktokenLoadError, match="download failed"):
        tc.load_encoding("corrupt-enc")
    assert modes == ["cache", "download"]
    assert tc._cooldown_until["corrupt-enc"] > time.monotonic()

    # Within the cooldown: immediate fallback, no further subprocess.
    for _ in range(2):
        with pytest.raises(tc.TiktokenLoadError, match="retrying after cooldown"):
            tc.load_encoding("corrupt-enc")
    assert modes == ["cache", "download"], "cooldown did not stop extra probes"

    # After the cooldown expires the corrupt entry is probed again and the repair
    # download is retried; that error re-arms the backoff, so a still-broken CDN
    # costs one attempt per window, never one per call.
    tc._cooldown_until.clear()
    with pytest.raises(tc.TiktokenLoadError, match="download failed"):
        tc.load_encoding("corrupt-enc")
    assert modes == ["cache", "download", "cache", "download"]
    assert tc._cooldown_until["corrupt-enc"] > time.monotonic()

    # A valid cache arrives; once the cooldown clears it is picked up.
    tc._cooldown_until.clear()
    tc._get_encoding.cache_clear()
    payload = _synthetic_payload("corrupt-enc")

    def fake_run_ok(mode: str, name: str, deadline: float) -> dict:
        modes.append(mode)
        return payload

    monkeypatch.setattr(tc, "_run_worker", fake_run_ok)

    enc = tc.load_encoding("corrupt-enc")
    assert isinstance(enc, tiktoken.Encoding)
    assert modes == ["cache", "download", "cache", "download", "cache"]
    assert "corrupt-enc" not in tc._cooldown_until


@pytest.mark.network
def test_offline_warm_cache_evaluate_token_counting_accuracy_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm cache + offline: the accuracy benchmark works without network."""
    import tiktoken

    from headroom.evals.batch_compression_eval import evaluate_token_counting_accuracy

    tiktoken.get_encoding("cl100k_base")
    assert "cl100k_base" in tiktoken.registry.ENCODINGS
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")

    tc._get_encoding.cache_clear()

    with patch("requests.get") as mock_get:
        result = evaluate_token_counting_accuracy()
        assert result.test_cases == 6
        assert result.reference_available is True
        assert result.ground_truth_counts is not None
        assert not mock_get.called


@pytest.mark.network
def test_online_corrupt_cache_repairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Online mode: corrupt cache entry is repaired by downloading a fresh copy.

    Requires CDN egress: a corrupt entry is repaired by re-downloading it, so a
    pre-populated cache cannot satisfy this case. Marked ``network``.
    """
    import hashlib

    import tiktoken

    tc._get_encoding.cache_clear()
    tiktoken.registry.ENCODINGS.clear()

    with tempfile.TemporaryDirectory() as cache_dir:
        url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
        cache_path = os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest())
        with open(cache_path, "wb") as f:
            f.write(b"corrupt tiktoken data")

        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", cache_dir)
        monkeypatch.setenv("HEADROOM_OFFLINE", "0")
        monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "60")

        enc = tc.load_encoding("cl100k_base")
        assert isinstance(enc, tiktoken.Encoding)
        assert enc.name == "cl100k_base"
        assert os.path.getsize(cache_path) > 100000  # valid .tiktoken file


@pytest.mark.network
def test_disk_load_miss_retryable_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline: a cache miss is retryable once the vocabulary is on disk.

    Requires network: the vocab is copied from a pre-populated cache, or the real
    cl100k_base is fetched from the CDN on a cold cache. Marked ``network`` and
    excluded from the default run; see the module's network setup section.
    """
    import tiktoken

    tc._get_encoding.cache_clear()
    tiktoken.registry.ENCODINGS.clear()

    with tempfile.TemporaryDirectory() as cache_dir:
        cache_path, saved = _warm_cl100k_cache(cache_dir, monkeypatch)
        tiktoken.registry.ENCODINGS.clear()
        tc._get_encoding.cache_clear()

        monkeypatch.setenv("HEADROOM_OFFLINE", "1")
        monkeypatch.setenv("HEADROOM_TIKTOKEN_LOAD_TIMEOUT_SECONDS", "2.0")

        enc = tc.load_encoding("cl100k_base")
        assert isinstance(enc, tiktoken.Encoding)
        assert enc.name == "cl100k_base"

        tc._get_encoding.cache_clear()
        tiktoken.registry.ENCODINGS.clear()

        os.remove(cache_path)

        with pytest.raises(tc.TiktokenLoadError) as exc_info:
            tc.load_encoding("cl100k_base")
        assert "not in local cache and HEADROOM_OFFLINE=1" in str(exc_info.value)
        assert tc._cooldown_until["cl100k_base"] > time.monotonic()

        cache_path.write_bytes(saved)  # the vocabulary lands on disk again
        tiktoken.registry.ENCODINGS.clear()
        tc._get_encoding.cache_clear()
        del tc._cooldown_until["cl100k_base"]  # the miss cooldown expires in real use

        enc2 = tc.load_encoding("cl100k_base")
        assert enc2.name == "cl100k_base"
        assert enc2.encode("hello world") == [15339, 1917]


def test_offline_accuracy_benchmark_reports_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline with cold cache: the benchmark reports no reference, no accuracy."""
    import tiktoken

    from headroom.evals.batch_compression_eval import evaluate_token_counting_accuracy

    tc._get_encoding.cache_clear()
    tiktoken.registry.ENCODINGS.clear()

    with tempfile.TemporaryDirectory() as cache_dir:
        monkeypatch.setenv("TIKTOKEN_CACHE_DIR", cache_dir)
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")

        result = evaluate_token_counting_accuracy()

        assert result.reference_available is False
        assert result.ground_truth_counts is None
        assert result.results == []
        assert result.exact_matches == 0
        assert "unavailable" in result.summary()
