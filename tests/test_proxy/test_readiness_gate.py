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


class _FakeKompress:
    def __init__(self) -> None:
        self.compressed: list[str] = []

    def compress(self, content: str, **_: object) -> SimpleNamespace:
        self.compressed.append(content)
        return SimpleNamespace(compressed=content[: len(content) // 2])


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HEADROOM_SKIP_UPSTREAM_CHECK", "1")
    monkeypatch.delenv(readiness.GATEWAY_ENV, raising=False)
    monkeypatch.delenv(readiness.REQUIRES_KOMPRESS_ENV, raising=False)
    readiness.clear_primes()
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
    assert kompress_loading.fake.compressed, "the self-test compress never ran"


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
