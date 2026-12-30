"""The generation of LiteLLM's price table, and memoisation keyed on it.

A price refresh replaces ``litellm.model_cost`` while request threads may be
pricing against it. A lookup that read the old table and finishes after the
refresh cleared Headroom's caches would store old rates again, and they would
serve every later request. Each published table therefore gets a new
generation, and memoised results are keyed on the generation read when the
lookup started: a result computed from a replaced table lands under an old
generation, where no later lookup reads it.

Outside :mod:`headroom.pricing`, whose package import pulls in litellm (~4s):
:mod:`headroom.proxy.savings_tracker` imports this at module scope, on the
proxy's startup path.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Generic, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

_generation = 0

_in_flight_lock = threading.Lock()
#: Generation -> LiteLLM lookups started at it that have not finished yet.
_in_flight: dict[int, int] = {}


def price_table_generation() -> int:
    """The generation of the price table published last."""
    return _generation


@contextmanager
def tracked_lookup() -> Iterator[int]:
    """Count a LiteLLM lookup as in flight until it exits; yields its generation.

    LiteLLM's own model-info caches are not keyed on the table. A lookup that
    read a replaced table can store its old rows there after a refresh cleared
    them, and they stay readable until that lookup finishes and clears them
    again. :func:`stale_lookups_in_flight` reports that window.
    """
    with _in_flight_lock:
        generation = _generation
        _in_flight[generation] = _in_flight.get(generation, 0) + 1
    try:
        yield generation
    finally:
        with _in_flight_lock:
            remaining = _in_flight[generation] - 1
            if remaining:
                _in_flight[generation] = remaining
            else:
                del _in_flight[generation]


def stale_lookups_in_flight() -> bool:
    """Whether a lookup, or a publication, that started at an older generation is still running."""
    with _in_flight_lock:
        return any(generation < _generation for generation in _in_flight)


def advance_price_table_generation() -> None:
    """Mark a newly published price table. Call after binding it, never before."""
    global _generation
    _generation += 1


#: Guards the two counts below. LiteLLM binds an installed table a few
#: milliseconds before it has replayed registered prices onto it, so pricing and
#: installing exclude each other.
_table_gate = threading.Condition()
_pricing = 0
_installing = False
#: ``held`` is set in a thread that is already pricing, so nested lookups pass.
_this_thread = threading.local()
#: How long an install waits for running lookups, which take milliseconds.
_INSTALL_WAIT_SECONDS = 10.0


@contextmanager
def complete_prices() -> Iterator[None]:
    """Price against a complete table: wait out an install, and hold off the next one.

    Use around everything that turns tokens into dollars, also as a decorator.
    The wait is the install itself, well under a second and at most once a day.
    """
    global _pricing
    if getattr(_this_thread, "held", False):
        yield
        return
    with _table_gate:
        _table_gate.wait_for(lambda: not _installing)
        _pricing += 1
    _this_thread.held = True
    try:
        yield
    finally:
        _this_thread.held = False
        with _table_gate:
            _pricing -= 1
            _table_gate.notify_all()


@contextmanager
def installing_prices() -> Iterator[None]:
    """Install a price table while nothing is priced. Raises ``TimeoutError`` if lookups never pause."""
    global _installing
    with _table_gate:
        if not _table_gate.wait_for(
            lambda: not _pricing and not _installing, timeout=_INSTALL_WAIT_SECONDS
        ):
            raise TimeoutError(
                f"price lookups still running after {_INSTALL_WAIT_SECONDS:g}s; table not installed"
            )
        _installing = True
    try:
        yield
    finally:
        with _table_gate:
            _installing = False
            _table_gate.notify_all()


class GenerationCached(Generic[P, R]):
    """``functools.lru_cache`` keyed on the price-table generation as well as the arguments."""

    def __init__(self, fn: Callable[P, R], maxsize: int) -> None:
        self._fn = fn
        self._cached = functools.lru_cache(maxsize=maxsize)(self._call_at)
        functools.update_wrapper(self, fn)

    def _call_at(self, generation: int, args: tuple[Any, ...], kwargs: tuple[Any, ...]) -> R:
        return self._fn(*args, **dict(kwargs))  # type: ignore[arg-type]

    @complete_prices()
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        generation = _generation
        # While an older-generation lookup runs, LiteLLM may serve the rows it
        # read from the replaced table: compute, but do not memoise.
        if stale_lookups_in_flight():
            return self._fn(*args, **kwargs)
        return self._cached(generation, args, tuple(sorted(kwargs.items())))

    def cache_clear(self) -> None:
        self._cached.cache_clear()

    def cache_info(self) -> Any:
        return self._cached.cache_info()


def generation_cached(maxsize: int) -> Callable[[Callable[P, R]], GenerationCached[P, R]]:
    """Decorator: memoise like ``lru_cache(maxsize)``, per price-table generation."""

    def decorate(fn: Callable[P, R]) -> GenerationCached[P, R]:
        return GenerationCached(fn, maxsize)

    return decorate
