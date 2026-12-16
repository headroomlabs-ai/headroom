"""When a gateway-facing proxy is ready for traffic, and extension prime hooks.

A gateway (LiteLLM, Kong) calling ``/v1/compress`` starts sending traffic the
moment ``/readyz`` says 200. The port binds before the Kompress model loads
(native init before the bind segfaults RHEL/CentOS 7-family hosts, #1908), so
on a fresh host the first conversations used to arrive while Kompress was
still loading and before extensions had condensed the text clients send on
every request. They saved less, and an extension that condensed a description
on call 2 rewrote the provider's cached prefix.

In gateway mode (``HEADROOM_COMPRESS_ALLOW_REMOTE`` set, or
``HEADROOM_READY_REQUIRES_KOMPRESS=1``) ``/readyz`` therefore answers 503 until:

1. the background Kompress warm-up has loaded the model and a self-test
   compress actually dropped words (skipped when Kompress is disabled, remote,
   or not warmed in the background; a warm-up or self-test that fails, or that
   together outlive ``KOMPRESS_WAIT_SECONDS``, makes the proxy ready without
   it, with a WARNING), and
2. every registered prime callback has returned, or
   ``HEADROOM_READY_PRIME_TIMEOUT_SECONDS`` (default 120) has passed, which
   makes the proxy ready anyway with a WARNING.

Only readiness is gated: the port binds and requests are served throughout. A
``/v1/compress`` that arrives first is answered without waiting and labelled
``kompress_warming`` (transforms and tags), so it is visible in the request log
and ``/stats``. Outside gateway mode ``/readyz`` is unchanged; primes still run
once, in the background. ``HEADROOM_READY_REQUIRES_KOMPRESS`` set to an off
value (``0``, ``false``) is the kill switch: it wins over
``HEADROOM_COMPRESS_ALLOW_REMOTE``.

Extensions register a prime from their ``install(app, config)``::

    from headroom.proxy.readiness import register_prime

    register_prime("my_extension", lambda timeout_seconds: warm_my_store(timeout_seconds))

A prime runs once per process, off the event loop, after Kompress has loaded.
It is given the seconds it has left and should return within them; one that
raises is logged and counts as done.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

REQUIRES_KOMPRESS_ENV = "HEADROOM_READY_REQUIRES_KOMPRESS"
GATEWAY_ENV = "HEADROOM_COMPRESS_ALLOW_REMOTE"
PRIME_TIMEOUT_ENV = "HEADROOM_READY_PRIME_TIMEOUT_SECONDS"
DEFAULT_PRIME_TIMEOUT_SECONDS = 120.0
#: How long readiness waits for the Kompress warm-up before going on without it.
KOMPRESS_WAIT_SECONDS = 600.0
#: Transform label and tag on a ``/v1/compress`` served before the proxy is ready.
WARMING_LABEL = "kompress_warming"

PrimeFn = Callable[[float], Any]
_primes: list[tuple[str, PrimeFn]] = []
_primes_lock = threading.Lock()


def register_prime(name: str, prime: PrimeFn) -> None:
    """Run ``prime(timeout_seconds)`` once at startup, after Kompress loads."""
    with _primes_lock:
        _primes.append((name, prime))


def registered_primes() -> list[tuple[str, PrimeFn]]:
    with _primes_lock:
        return list(_primes)


def clear_primes() -> None:
    """Forget every registered prime (tests)."""
    with _primes_lock:
        _primes.clear()


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def gateway_mode() -> bool:
    """True when ``/readyz`` waits for Kompress and the primes. An explicit
    ``HEADROOM_READY_REQUIRES_KOMPRESS`` decides; unset, gateway mode does."""
    if os.environ.get(REQUIRES_KOMPRESS_ENV, "").strip():
        return _env_on(REQUIRES_KOMPRESS_ENV)
    return _env_on(GATEWAY_ENV)


def prime_timeout_seconds() -> float:
    raw = os.environ.get(PRIME_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_PRIME_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    # Thread.join raises OverflowError past TIMEOUT_MAX, which would strand
    # readiness in "priming"; infinity and NaN are not budgets either.
    if not math.isfinite(value) or value > threading.TIMEOUT_MAX:
        log.warning(
            "%s=%r is not a finite number of seconds; using %.0f",
            PRIME_TIMEOUT_ENV,
            raw,
            DEFAULT_PRIME_TIMEOUT_SECONDS,
        )
        return DEFAULT_PRIME_TIMEOUT_SECONDS
    return max(0.0, value)


class ReadinessGate:
    """Startup sequence (Kompress, then primes) and whether ``/readyz`` waits for it."""

    def __init__(self, *, required: bool) -> None:
        self.required = required
        self.state = "starting"
        self.kompress_seconds: float | None = None
        #: Whether Kompress loaded and passed its self-test; None when not waited for.
        self.kompress_loaded: bool | None = None
        self.prime_seconds: float | None = None
        self.ready_seconds: float | None = None
        self.primes_timed_out: list[str] = []
        self._started = time.monotonic()
        self._thread: threading.Thread | None = None

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    @property
    def warming(self) -> bool:
        """True until the startup sequence has finished, required or not."""
        return not self.ready

    def check(self) -> dict[str, Any]:
        """Fields for the ``/readyz`` check."""
        return {
            "state": self.state,
            "kompress_seconds": _rounded(self.kompress_seconds),
            "kompress_loaded": self.kompress_loaded,
            "prime_seconds": _rounded(self.prime_seconds),
            "ready_seconds": _rounded(self.ready_seconds),
            "primes_timed_out": list(self.primes_timed_out),
        }

    def start(
        self,
        *,
        wait_kompress: Callable[[], bool] | None = None,
        self_test: Callable[[], bool] | None = None,
    ) -> None:
        """Run the sequence once: inline when there is nothing to wait for,
        otherwise on a daemon thread.

        ``wait_kompress`` blocks until the Kompress warm-up has finished and
        returns whether the model loaded; ``self_test`` runs a tiny compress.
        Both are ``None`` when there is no local warm-up to wait for. Each runs
        on its own worker within what is left of ``KOMPRESS_WAIT_SECONDS``: a
        native call that never returns cannot hold readiness.
        """
        if self.state != "starting" or self._thread is not None:
            return
        if wait_kompress is None and not registered_primes():
            self._run(None, None)  # ready before the first probe, no race
            return
        self._thread = threading.Thread(
            target=self._run,
            args=(wait_kompress, self_test),
            name="headroom-readiness",
            daemon=True,
        )
        self._thread.start()

    def _run(
        self,
        wait_kompress: Callable[[], bool] | None,
        self_test: Callable[[], bool] | None,
    ) -> None:
        kompress_note = "Kompress not waited for"
        if wait_kompress is not None:
            self.state = "loading_kompress"
            deadline = time.monotonic() + KOMPRESS_WAIT_SECONDS
            loaded = _call_within(wait_kompress, "Kompress warm-up", deadline)
            if loaded and self_test is not None:
                loaded = _call_within(self_test, "Kompress self-test", deadline)
            self.kompress_seconds = time.monotonic() - self._started
            self.kompress_loaded = loaded
            if loaded:
                kompress_note = f"Kompress loaded in {self.kompress_seconds:.1f} s"
                log.info("Kompress: loaded and self-tested in %.1f s", self.kompress_seconds)
            else:
                kompress_note = "Kompress unavailable"
                log.warning(
                    "Kompress did not load (see the warm-up log above); the proxy "
                    "becomes ready without it and requests skip Kompress until it loads"
                )
        self.state = "priming"
        primed = time.monotonic()
        self.primes_timed_out = run_primes(prime_timeout_seconds())
        self.prime_seconds = time.monotonic() - primed
        self.ready_seconds = time.monotonic() - self._started
        self.state = "ready"
        if not self.required and wait_kompress is None and self.prime_seconds < 0.05:
            return  # nothing happened worth a line
        log.info(
            "Headroom ready (%s, primed in %.1f s; %.1f s after startup)%s",
            kompress_note,
            self.prime_seconds,
            self.ready_seconds,
            "" if self.required else " [readiness not gated: not gateway mode]",
        )


def run_primes(timeout_seconds: float) -> list[str]:
    """Run every registered prime, each on its own daemon thread, within one
    shared budget; the names of those still running when it ran out."""
    primes = registered_primes()
    if not primes:
        return []
    deadline = time.monotonic() + timeout_seconds
    threads: list[tuple[str, threading.Thread]] = []
    for name, prime in primes:
        thread = threading.Thread(
            target=_run_prime,
            args=(name, prime, timeout_seconds),
            name=f"headroom-prime-{name}",
            daemon=True,
        )
        thread.start()
        threads.append((name, thread))
    late: list[str] = []
    for name, thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            late.append(name)
    if late:
        log.warning(
            "prime hooks still running after %s=%.0f s, ready without them: %s",
            PRIME_TIMEOUT_ENV,
            timeout_seconds,
            ", ".join(late),
        )
    return late


def _run_prime(name: str, prime: PrimeFn, timeout_seconds: float) -> None:
    started = time.monotonic()
    try:
        prime(timeout_seconds)
    except Exception:  # noqa: BLE001 - one extension's prime must not stop readiness
        log.warning("prime hook %r failed; continuing without it", name, exc_info=True)
        return
    log.info("prime hook %r finished in %.1f s", name, time.monotonic() - started)


def _call_within(fn: Callable[[], bool], what: str, deadline: float) -> bool:
    """``fn()`` on a daemon thread, waited for until ``deadline`` (monotonic);
    False when it raised or was still running then (it is left to finish)."""
    result: list[bool] = []

    def target() -> None:
        try:
            result.append(bool(fn()))
        except Exception:  # noqa: BLE001 - a failed step means "not loaded", never a crash
            log.warning("%s failed", what, exc_info=True)

    thread = threading.Thread(target=target, name="headroom-readiness-step", daemon=True)
    thread.start()
    thread.join(max(0.0, deadline - time.monotonic()))
    if thread.is_alive():
        log.warning(
            "%s still running after KOMPRESS_WAIT_SECONDS=%.0f s; readiness goes on without it",
            what,
            KOMPRESS_WAIT_SECONDS,
        )
        return False
    return bool(result and result[0])


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 2)
