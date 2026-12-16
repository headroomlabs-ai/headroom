"""In gateway mode /readyz waits for Kompress and the extension primes.

A gateway (LiteLLM, Kong) sends real traffic the moment /readyz says 200. On a
fresh host that used to be before Kompress had loaded (~12 s) and before the
extensions had condensed the text clients resend every turn (~10 s), so early
conversations saved less and a description condensed on call 2 broke the
provider's prompt cache. The port must still bind first (#1908), so only
readiness is gated.
"""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from headroom.proxy import readiness
from headroom.proxy.server import HeadroomProxy, ProxyConfig, create_app
from headroom.transforms.kompress_compressor import KompressConfig


class _FakeKompress:
    """Stands in for KompressCompressor: built from a config, halves its input."""

    calls: list[tuple[str, bool]] = []
    drops_words = True

    def __init__(self, config: KompressConfig | None = None) -> None:
        self.config = config or KompressConfig()
        self._degraded_reason: str | None = None

    def compress(self, content: str, **_: object) -> SimpleNamespace:
        _FakeKompress.calls.append((content, self.config.enable_ccr))
        n = len(content.split())
        kept = n // 2 if _FakeKompress.drops_words else n
        return SimpleNamespace(compressed=content, original_tokens=n, compressed_tokens=kept)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HEADROOM_SKIP_UPSTREAM_CHECK", "1")
    monkeypatch.delenv(readiness.GATEWAY_ENV, raising=False)
    monkeypatch.delenv(readiness.REQUIRES_KOMPRESS_ENV, raising=False)
    readiness.clear_primes()
    _FakeKompress.calls = []
    _FakeKompress.drops_words = True
    yield
    readiness.clear_primes()


@pytest.fixture
def kompress_loading(monkeypatch: pytest.MonkeyPatch):
    """A Kompress background warm-up that finishes when the test sets the event."""
    release = threading.Event()
    fake = _FakeKompress()
    original = HeadroomProxy._start_readiness_gate

    def with_fake_warmup(self: HeadroomProxy) -> None:
        def warm() -> None:
            release.wait(10)
            self.warmup.kompress.mark_loaded(handle=fake, backend="fake")

        self._kompress_warm_compressor = fake
        self._kompress_warm_thread = threading.Thread(target=warm, daemon=True)
        self._kompress_warm_thread.start()
        original(self)

    monkeypatch.setattr(HeadroomProxy, "_start_readiness_gate", with_fake_warmup)
    return SimpleNamespace(release=release, fake=fake)


def _client() -> TestClient:
    config = ProxyConfig(
        optimize=False, cache_enabled=False, rate_limit_enabled=False, cost_tracking_enabled=False
    )
    return TestClient(create_app(config), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))


def _wait_ready(client: TestClient) -> dict:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get("/readyz")
        if response.status_code == 200:
            return response.json()
        time.sleep(0.02)
    raise AssertionError(f"never ready: {response.json()['checks']['readiness']}")


def test_gateway_readyz_is_503_until_kompress_loads_and_self_tests(
    monkeypatch: pytest.MonkeyPatch, kompress_loading: SimpleNamespace
) -> None:
    monkeypatch.setenv(readiness.GATEWAY_ENV, "1")
    with _client() as client:
        response = client.get("/readyz")
        assert response.status_code == 503
        check = response.json()["checks"]["readiness"]
        assert check["state"] == "loading_kompress"
        assert check["status"] == "unhealthy"

        kompress_loading.release.set()
        check = _wait_ready(client)["checks"]["readiness"]

    assert check["state"] == "ready"
    assert check["kompress_seconds"] is not None
    assert check["kompress_loaded"] is True
    # The probe ran on a CCR-free copy, so it stored nothing.
    assert _FakeKompress.calls and all(not ccr for _, ccr in _FakeKompress.calls)


def test_outside_gateway_mode_readyz_does_not_wait_for_kompress(
    kompress_loading: SimpleNamespace,
) -> None:
    with _client() as client:
        response = client.get("/readyz")
        kompress_loading.release.set()

    assert response.status_code == 200
    assert response.json()["checks"]["readiness"]["status"] == "disabled"


def test_compress_while_warming_is_answered_and_labelled(
    monkeypatch: pytest.MonkeyPatch, kompress_loading: SimpleNamespace
) -> None:
    monkeypatch.setenv(readiness.GATEWAY_ENV, "1")
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello there"}]}
    with _client() as client:
        warming = client.post("/v1/compress", json=body)
        kompress_loading.release.set()
        _wait_ready(client)
        warm = client.post("/v1/compress", json=body)

    assert warming.status_code == 200
    assert readiness.WARMING_LABEL in warming.json()["transforms_applied"]
    assert readiness.WARMING_LABEL not in warm.json()["transforms_applied"]


def test_gateway_readyz_waits_for_a_registered_prime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(readiness.REQUIRES_KOMPRESS_ENV, "1")
    release = threading.Event()
    budgets: list[float] = []

    def prime(timeout_seconds: float) -> None:
        budgets.append(timeout_seconds)
        release.wait(10)

    readiness.register_prime("test_prime", prime)
    with _client() as client:
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json()["checks"]["readiness"]["state"] == "priming"
        release.set()
        _wait_ready(client)

    assert budgets == [readiness.DEFAULT_PRIME_TIMEOUT_SECONDS]


def test_a_prime_past_its_budget_does_not_hold_readiness(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(readiness.PRIME_TIMEOUT_ENV, "0.2")
    stuck = threading.Event()
    readiness.register_prime("stuck", lambda _t: stuck.wait(10))
    readiness.register_prime("broken", lambda _t: 1 / 0)
    gate = readiness.ReadinessGate(required=True)

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger=readiness.__name__):
        gate.start()
        while not gate.ready and time.monotonic() - started < 5:
            time.sleep(0.01)
    stuck.set()

    assert gate.ready
    assert time.monotonic() - started < 2
    assert gate.primes_timed_out == ["stuck"]
    assert "prime hook 'broken' failed" in caplog.text


def test_a_self_test_that_drops_nothing_means_kompress_did_not_load(
    monkeypatch: pytest.MonkeyPatch, kompress_loading: SimpleNamespace
) -> None:
    """Kompress passes short or failing input through unchanged: that is not a pass."""
    monkeypatch.setenv(readiness.GATEWAY_ENV, "1")
    _FakeKompress.drops_words = False
    with _client() as client:
        kompress_loading.release.set()
        check = _wait_ready(client)["checks"]["readiness"]

    assert _FakeKompress.calls, "the self-test compress never ran"
    assert check["kompress_loaded"] is False


def test_a_warm_up_that_never_ends_does_not_hold_readiness(
    monkeypatch: pytest.MonkeyPatch, kompress_loading: SimpleNamespace
) -> None:
    monkeypatch.setenv(readiness.GATEWAY_ENV, "1")
    monkeypatch.setattr(readiness, "KOMPRESS_WAIT_SECONDS", 0.2)
    with _client() as client:  # the warm-up is never released
        check = _wait_ready(client)["checks"]["readiness"]
    kompress_loading.release.set()

    assert check["kompress_loaded"] is False
    assert not _FakeKompress.calls


def test_a_self_test_stuck_in_inference_does_not_hold_readiness(
    monkeypatch: pytest.MonkeyPatch, kompress_loading: SimpleNamespace
) -> None:
    """The model loaded, then its first inference never returned (a native call
    cannot be interrupted): primes still run and /readyz turns 200 while the
    self-test is still blocked."""
    monkeypatch.setenv(readiness.GATEWAY_ENV, "1")
    monkeypatch.setattr(readiness, "KOMPRESS_WAIT_SECONDS", 0.3)
    blocked, primed = threading.Event(), threading.Event()
    monkeypatch.setattr(_FakeKompress, "compress", lambda self, *a, **k: blocked.wait(10))
    readiness.register_prime("marker", lambda _t: primed.set())
    try:
        with _client() as client:
            kompress_loading.release.set()
            check = _wait_ready(client)["checks"]["readiness"]
            assert not blocked.is_set()  # inference is still stuck
    finally:
        blocked.set()

    assert primed.is_set()
    assert check["kompress_loaded"] is False


def test_requires_kompress_off_wins_over_gateway_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """``HEADROOM_READY_REQUIRES_KOMPRESS=0`` is the documented kill switch,
    also when ``HEADROOM_COMPRESS_ALLOW_REMOTE`` turns gateway mode on."""
    monkeypatch.setenv(readiness.GATEWAY_ENV, "1")
    monkeypatch.setenv(readiness.REQUIRES_KOMPRESS_ENV, "0")
    release = threading.Event()
    readiness.register_prime("held", lambda _t: release.wait(10))
    try:
        with _client() as client:
            response = client.get("/readyz")
    finally:
        release.set()

    assert response.status_code == 200, response.json()
    assert response.json()["checks"]["readiness"]["status"] == "disabled"


@pytest.mark.parametrize("raw", ["inf", "nan", "1e300", "soon"])
def test_a_prime_timeout_that_cannot_be_waited_on_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv(readiness.PRIME_TIMEOUT_ENV, raw)
    assert readiness.prime_timeout_seconds() == readiness.DEFAULT_PRIME_TIMEOUT_SECONDS
