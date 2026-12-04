"""Pause Kompress while it keeps paying for almost nothing (#5105).

Kompress is the one compressor whose cost is seconds rather than
milliseconds, and on a CPU-only host it can run all day for a fraction of a
percent of savings: #5105 measured 43,547 tokens saved out of 78.9M input
for ~1,470 CPU-seconds and up to 24 s added to a request, with the slowest
requests saving nothing at all.

:class:`KompressYieldGovernor` watches a rolling window of Kompress calls.
When the window is full and the calls in it saved less than
``HEADROOM_KOMPRESS_MIN_YIELD`` of the tokens they were given, Kompress is
paused for ``HEADROOM_KOMPRESS_YIELD_COOLDOWN_SECONDS``: blocks pass through
unchanged instead of waiting on the model. After the pause the window starts
empty, so Kompress is measured again on current traffic.

Off unless ``HEADROOM_KOMPRESS_MIN_YIELD`` is set to a positive fraction.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable

logger = logging.getLogger(__name__)

MIN_YIELD_ENV = "HEADROOM_KOMPRESS_MIN_YIELD"
WINDOW_ENV = "HEADROOM_KOMPRESS_YIELD_WINDOW"
COOLDOWN_ENV = "HEADROOM_KOMPRESS_YIELD_COOLDOWN_SECONDS"

DEFAULT_WINDOW = 20
DEFAULT_COOLDOWN_SECONDS = 600.0


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        logger.warning("Ignoring %s=%r: not a number", name, os.environ.get(name))
        return default


class KompressYieldGovernor:
    """Rolling yield check that pauses Kompress when it keeps saving almost nothing.

    Thread-safe: one router serves concurrent requests.
    """

    def __init__(
        self,
        *,
        min_yield: float = 0.0,
        window: int = DEFAULT_WINDOW,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_yield = max(0.0, min(1.0, min_yield))
        self.window = max(1, int(window))
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._calls: deque[tuple[int, int, float]] = deque(maxlen=self.window)
        self._paused_until = 0.0
        self.pauses = 0
        self.skipped_calls = 0

    @classmethod
    def from_env(cls) -> KompressYieldGovernor:
        return cls(
            min_yield=_env_float(MIN_YIELD_ENV, 0.0),
            window=int(_env_float(WINDOW_ENV, DEFAULT_WINDOW)),
            cooldown_seconds=_env_float(COOLDOWN_ENV, DEFAULT_COOLDOWN_SECONDS),
        )

    @property
    def enabled(self) -> bool:
        return self.min_yield > 0.0

    def paused(self) -> bool:
        """Whether Kompress should be skipped now. Counts each skipped call."""
        if not self.enabled:
            return False
        with self._lock:
            if self._clock() < self._paused_until:
                self.skipped_calls += 1
                return True
            return False

    def record(self, input_tokens: int, output_tokens: int, elapsed_seconds: float) -> None:
        """Record one finished Kompress call; may start a pause."""
        if not self.enabled or input_tokens <= 0:
            return
        with self._lock:
            saved = max(0, input_tokens - max(0, output_tokens))
            self._calls.append((input_tokens, saved, max(0.0, elapsed_seconds)))
            if len(self._calls) < self.window:
                return
            total_in = sum(call[0] for call in self._calls)
            total_saved = sum(call[1] for call in self._calls)
            total_seconds = sum(call[2] for call in self._calls)
            achieved = total_saved / total_in if total_in else 0.0
            if achieved >= self.min_yield:
                return
            self._paused_until = self._clock() + self.cooldown_seconds
            self._calls.clear()
            self.pauses += 1
        logger.warning(
            "Kompress paused for %.0fs: its last %d calls saved %d of %d tokens (%.3f%%, "
            "below %s=%.3f%%) for %.1fs of compute. Blocks pass through unchanged until "
            "then; Kompress is measured again afterwards.",
            self.cooldown_seconds,
            self.window,
            total_saved,
            total_in,
            achieved * 100.0,
            MIN_YIELD_ENV,
            self.min_yield * 100.0,
            total_seconds,
        )

    def stats(self) -> dict[str, float | int | bool]:
        with self._lock:
            remaining = max(0.0, self._paused_until - self._clock())
            return {
                "enabled": self.enabled,
                "min_yield": self.min_yield,
                "window": self.window,
                "pauses": self.pauses,
                "skipped_calls": self.skipped_calls,
                "paused_seconds_remaining": round(remaining, 1),
            }
