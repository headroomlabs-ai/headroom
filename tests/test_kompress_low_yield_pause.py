"""Pause Kompress while it keeps saving almost nothing (#5105).

The reporter measured 0.055 % savings for ~1,470 CPU-seconds a day and up to
24 s added to a request, with the slowest requests saving nothing. With
``HEADROOM_KOMPRESS_MIN_YIELD`` set, a window of low-yield Kompress calls
pauses the model for a cooldown and blocks pass through unchanged.

A stub stands in for Kompress: the real model is not in CI, and what matters
is how often the slow stage is entered, not how slow it is.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import pytest

from headroom.transforms import content_router as cr
from headroom.transforms.kompress_yield import KompressYieldGovernor

_PROSE = " ".join(
    "analysis deployment configuration throughput latency pipeline compression".split() * 60
)


@dataclass
class _Result:
    compressed: str
    compressed_tokens: int


class _Kompress:
    """Ready stub: costs ``per_call_s`` and keeps ``keep`` of the text."""

    def __init__(self, keep: float = 1.0, per_call_s: float = 0.0) -> None:
        self.keep = keep
        self.per_call_s = per_call_s
        self.calls = 0

    def is_ready(self) -> bool:
        return True

    def ensure_background_load(self) -> None:  # pragma: no cover
        raise AssertionError("stub is always ready")

    def compress(self, text: str, **_kwargs: object) -> _Result:
        self.calls += 1
        if self.per_call_s:
            time.sleep(self.per_call_s)
        out = text[: max(1, int(len(text) * self.keep))]
        return _Result(compressed=out, compressed_tokens=cr._estimate_tokens(out))


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _router(monkeypatch, stub: _Kompress) -> cr.ContentRouter:
    monkeypatch.setattr(cr.ContentRouter, "_get_kompress", lambda self: stub)
    return cr.ContentRouter(cr.ContentRouterConfig(enable_kompress=True))


def _block(i: int) -> str:
    return f"{_PROSE} block {i}"


# --- governor -----------------------------------------------------------


def test_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("HEADROOM_KOMPRESS_MIN_YIELD", raising=False)
    governor = KompressYieldGovernor.from_env()
    for _ in range(100):
        governor.record(governor.admit(), 1000, 1000, 1.0)
    assert not governor.enabled
    assert governor.admit() is not None


def test_pauses_after_a_full_window_below_the_yield() -> None:
    clock = _Clock()
    governor = KompressYieldGovernor(min_yield=0.05, window=4, cooldown_seconds=60, clock=clock)

    for _ in range(3):
        governor.record(governor.admit(), 1000, 995, 2.0)
        assert governor.admit() is not None, "a partial window must not pause"
    governor.record(governor.admit(), 1000, 995, 2.0)  # 0.5 % saved over the window

    assert governor.admit() is None
    assert governor.stats()["pauses"] == 1


def test_good_yield_never_pauses() -> None:
    governor = KompressYieldGovernor(min_yield=0.05, window=4, cooldown_seconds=60)
    for _ in range(20):
        governor.record(governor.admit(), 1000, 500, 2.0)
    assert governor.admit() is not None


def test_pause_ends_after_the_cooldown_and_measures_again() -> None:
    clock = _Clock()
    governor = KompressYieldGovernor(min_yield=0.05, window=2, cooldown_seconds=60, clock=clock)
    governor.record(governor.admit(), 1000, 1000, 1.0)
    governor.record(governor.admit(), 1000, 1000, 1.0)
    assert governor.admit() is None

    clock.now += 61
    assert governor.admit() is not None
    governor.record(governor.admit(), 1000, 1000, 1.0)
    assert governor.admit() is not None, "the window restarts empty after a pause"


@pytest.mark.parametrize("value", ["lots", "nan", "inf", "-inf", "1e30", "-1", "0"])
def test_bad_env_values_fall_back_without_raising(monkeypatch, value) -> None:
    monkeypatch.delenv("HEADROOM_KOMPRESS_MIN_YIELD", raising=False)
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", value)
    if value != "0":  # a zero cooldown is valid; a zero window is not
        monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_COOLDOWN_SECONDS", value)
    governor = KompressYieldGovernor.from_env()
    assert governor.window == 20
    assert governor.cooldown_seconds == 600.0


@pytest.mark.parametrize("value", ["lots", "nan", "inf", "2", "-0.1"])
def test_bad_min_yield_leaves_the_pause_off(monkeypatch, value) -> None:
    monkeypatch.setenv("HEADROOM_KOMPRESS_MIN_YIELD", value)
    assert not KompressYieldGovernor.from_env().enabled


def test_router_starts_with_a_non_finite_window(monkeypatch) -> None:
    monkeypatch.delenv("HEADROOM_KOMPRESS_MIN_YIELD", raising=False)
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", "nan")
    router = cr.ContentRouter(cr.ContentRouterConfig(enable_kompress=True))
    assert router._kompress_yield.window == 20


def test_calls_admitted_before_a_pause_do_not_extend_it() -> None:
    clock = _Clock()
    governor = KompressYieldGovernor(min_yield=0.05, window=2, cooldown_seconds=60, clock=clock)
    tickets = [governor.admit() for _ in range(4)]  # four calls already running

    governor.record(tickets[0], 1000, 1000, 1.0)
    governor.record(tickets[1], 1000, 1000, 1.0)  # fills the window: pause
    clock.now += 10
    governor.record(tickets[2], 1000, 1000, 1.0)  # late, from before the pause
    governor.record(tickets[3], 1000, 1000, 1.0)

    assert governor.admit() is None
    clock.now += 51  # 61 s after the pause started
    fresh = governor.admit()
    assert fresh is not None, "late results must not have restarted the cooldown"
    governor.record(fresh, 1000, 1000, 1.0)
    assert governor.admit() is not None, "the new window holds only post-pause calls"
    assert governor.stats()["pauses"] == 1


# --- router ---------------------------------------------------------------


def test_router_stops_calling_kompress_while_it_saves_nothing(monkeypatch, caplog) -> None:
    monkeypatch.setenv("HEADROOM_KOMPRESS_MIN_YIELD", "0.005")
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", "5")
    stub = _Kompress(keep=1.0)  # returns the block unchanged: zero yield
    router = _router(monkeypatch, stub)

    with caplog.at_level(logging.WARNING, logger="headroom.transforms.kompress_yield"):
        outputs = [router._try_ml_compressor(_block(i), "")[0] for i in range(20)]

    assert stub.calls == 5, "Kompress runs for one window, then pauses"
    assert outputs == [_block(i) for i in range(20)], "paused blocks pass through unchanged"
    assert any("Kompress paused" in r.getMessage() for r in caplog.records)
    assert router._kompress_yield.stats()["skipped_calls"] == 15


def test_router_keeps_kompress_when_it_saves(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_KOMPRESS_MIN_YIELD", "0.005")
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", "5")
    stub = _Kompress(keep=0.5)
    router = _router(monkeypatch, stub)

    for i in range(20):
        router._try_ml_compressor(_block(i), "")

    assert stub.calls == 20


def test_router_unchanged_without_the_setting(monkeypatch) -> None:
    monkeypatch.delenv("HEADROOM_KOMPRESS_MIN_YIELD", raising=False)
    stub = _Kompress(keep=1.0)
    router = _router(monkeypatch, stub)

    for i in range(20):
        router._try_ml_compressor(_block(i), "")

    assert stub.calls == 20


def test_paused_router_saves_the_ml_time(monkeypatch) -> None:
    """The #5105 shape: slow calls that save nothing. Paused, they cost nothing."""
    monkeypatch.setenv("HEADROOM_KOMPRESS_MIN_YIELD", "0.005")
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", "3")
    monkeypatch.setenv("HEADROOM_ML_STAGE_DEADLINE_SECONDS", "0")
    stub = _Kompress(keep=1.0, per_call_s=0.05)
    router = _router(monkeypatch, stub)

    started = time.monotonic()
    for i in range(20):
        router._try_ml_compressor(_block(i), "")
    elapsed = time.monotonic() - started

    assert stub.calls == 3
    assert elapsed < 20 * 0.05 / 2, f"expected the pause to skip most ML time, took {elapsed:.2f}s"


class _WordCountPassthrough(_Kompress):
    """Like local Kompress on saturation: the text unchanged, its WORD count as tokens."""

    def compress(self, text: str, **_kwargs: object) -> _Result:
        self.calls += 1
        return _Result(compressed=text, compressed_tokens=len(text.split()))


def test_unchanged_text_reported_as_a_word_count_is_zero_saving(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_KOMPRESS_MIN_YIELD", "0.005")
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", "5")
    stub = _WordCountPassthrough()
    router = _router(monkeypatch, stub)
    assert len(_block(0).split()) < cr._estimate_tokens(_block(0)), "the mismatch under test"

    for i in range(20):
        router._try_ml_compressor(_block(i), "")

    assert stub.calls == 5, "unchanged blocks saved nothing, whatever count Kompress reported"


@dataclass
class _PairedResult:
    compressed: str
    original_tokens: int
    compressed_tokens: int


_MARKER = " [40 items compressed to 4. Retrieve more: hash=abc123def456]"


class _MixedKompress(_Kompress):
    """Alternates the two shapes real Kompress returns.

    Odd calls give up: the text unchanged, with its word count. Even calls
    return a marked result keeping ``keep`` of the text, with paired counts
    from ``payload_tokens``, as local and remote Kompress report them.
    """

    def __init__(self, keep: float) -> None:
        super().__init__()
        self.keep_marked = keep

    def compress(self, text: str, **_kwargs: object) -> object:
        from headroom.transforms.kompress_compressor import payload_tokens

        self.calls += 1
        if self.calls % 2:
            return _Result(compressed=text, compressed_tokens=len(text.split()))
        out = text[: int(len(text) * self.keep_marked)] + _MARKER
        return _PairedResult(
            compressed=out,
            original_tokens=payload_tokens(text),
            compressed_tokens=payload_tokens(out),
        )


def _window_saving(keep: float) -> float:
    """Saving of one unchanged + one marked call, in the governor's unit (characters)."""
    text = _block(0)
    saved = len(text) - len(text[: int(len(text) * keep)] + _MARKER)
    return saved / (2 * len(text))


def test_mixed_window_with_a_useful_marked_result_does_not_pause(monkeypatch) -> None:
    """Unchanged + marked in one window, one unit (review on #5188)."""
    monkeypatch.setenv("HEADROOM_KOMPRESS_MIN_YIELD", "0.10")
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", "2")
    assert _window_saving(0.7) > 0.10, "the window saves enough (the case under test)"
    stub = _MixedKompress(keep=0.7)
    router = _router(monkeypatch, stub)

    for i in range(6):
        router._try_ml_compressor(_block(i), "")

    assert stub.calls == 6
    assert router._kompress_yield.stats()["pauses"] == 0


def test_mixed_window_below_the_threshold_pauses(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_KOMPRESS_MIN_YIELD", "0.07")
    monkeypatch.setenv("HEADROOM_KOMPRESS_YIELD_WINDOW", "2")
    assert _window_saving(0.85) < 0.07, "the window saves too little (the case under test)"
    stub = _MixedKompress(keep=0.85)
    router = _router(monkeypatch, stub)

    for i in range(6):
        router._try_ml_compressor(_block(i), "")

    assert stub.calls == 2, "one low-yield window, then Kompress is paused"
    assert router._kompress_yield.stats()["pauses"] == 1


def test_yield_accounting_never_loads_a_tokenizer(monkeypatch) -> None:
    """A cold vocabulary load must not block accounting (review on #5188)."""
    import threading

    import tiktoken

    from headroom.transforms import kompress_compressor

    release = threading.Event()
    loads: list[str] = []

    def stalled_loader(name: str) -> object:
        loads.append(name)
        release.wait(5)  # a download that never answers
        raise RuntimeError("vocabulary unavailable")

    monkeypatch.setattr(kompress_compressor, "_payload_encoder", None)
    monkeypatch.setattr(tiktoken, "get_encoding", stalled_loader)
    text = _block(0)
    results = [
        _Result(compressed=text, compressed_tokens=len(text.split())),
        _PairedResult(compressed=text[:100] + _MARKER, original_tokens=1, compressed_tokens=1),
    ]
    counts: list[tuple[int, int]] = []
    worker = threading.Thread(
        target=lambda: counts.extend(cr._kompress_yield_counts(text, r) for r in results)
    )

    worker.start()
    worker.join(timeout=1.0)
    blocked = worker.is_alive()
    release.set()
    worker.join()

    assert not blocked, "yield accounting waited on the vocabulary load"
    assert loads == []
    assert counts == [(len(text), len(text)), (len(text), len(text[:100] + _MARKER))]
