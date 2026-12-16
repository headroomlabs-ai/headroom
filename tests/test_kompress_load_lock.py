"""The Kompress model load must not block callers for as long as the load takes.

``_kompress_lock`` is held across the whole load: ONNX/PyTorch session build,
``from transformers import AutoTokenizer`` (which pulls torch in through
``dlopen``) and the tokenizer load. On a degraded filesystem that import alone
was measured at 156.9 s wall for 2.8 s CPU (#4967), and every other Kompress
caller queues on the lock for the duration -- on the proxy's request path that
is a frozen request with no CPU burned and no asyncio timeout able to fire.

These tests pin the bound: a caller waits at most
``HEADROOM_KOMPRESS_LOAD_LOCK_TIMEOUT_SECONDS`` (default 10 s), then gets
:class:`KompressModelBusy` -- a :class:`KompressModelNotCached` subclass, so
every existing passthrough/fallback handler already covers it -- and a wait that
*does* succeed returns the loader's cached entry instead.

The late 2026-11-24 finding was narrower: with ``transformers`` already loaded,
the availability probes (``_is_onnx_available``/``_is_pytorch_available``) each
import their own native dependency *before* ``transformers``, and only the
``transformers`` import sat under the budget. Pausing ``onnxruntime`` or
``safetensors``/``torch`` in ``exec_module`` therefore left the first probe
unbounded -- a 20 ms call blocked past 150 ms and answered only after the pause
was released. Since commit ``0c6ffc8b`` the *complete* probes run on the import
worker under the shared deadline, so the same 20 ms budget reports
:class:`KompressModelBusy` while the initialiser is still paused.
"""

from __future__ import annotations

import builtins
import contextlib
import importlib
import importlib.machinery
import logging
import sys
import threading
import time
from types import ModuleType
from unittest.mock import patch

import pytest

from headroom.transforms import kompress_compressor as kc

ENV = kc.KOMPRESS_LOAD_LOCK_TIMEOUT_ENV


def _drain_import_threads(timeout: float = 5.0) -> None:
    """Let in-flight import workers finish: one still holding the module lock
    would make the next test's import look like it never started."""
    for worker, _box in list(kc._inflight_imports.values()):
        worker.join(timeout)
    kc._inflight_imports.clear()


@pytest.fixture(autouse=True)
def _clean_lock(monkeypatch):
    """Guarantee the module lock is free, so a leaked test cannot poison others."""
    monkeypatch.delenv(ENV, raising=False)
    # A leftover import worker would be joined instead of the import these tests measure.
    _drain_import_threads()
    if kc._kompress_lock.locked():  # pragma: no cover - defensive
        kc._kompress_lock.release()
    yield
    while kc._kompress_lock.locked():  # pragma: no cover - defensive
        kc._kompress_lock.release()


def test_budget_parsing(monkeypatch):
    assert kc._load_lock_budget_seconds() == kc._DEFAULT_LOAD_LOCK_TIMEOUT_SECONDS

    monkeypatch.setenv(ENV, "2.5")
    assert kc._load_lock_budget_seconds() == 2.5

    monkeypatch.setenv(ENV, "0")
    assert kc._load_lock_budget_seconds() == 0.0

    for raw in ("nan", "inf", "-inf", "1e999", "-1", "junk"):
        monkeypatch.setenv(ENV, raw)
        assert kc._load_lock_budget_seconds() == kc._DEFAULT_LOAD_LOCK_TIMEOUT_SECONDS, raw


def test_busy_is_a_not_cached_error():
    """Callers already fall back to the non-ML path on ``KompressModelNotCached``."""
    assert issubclass(kc.KompressModelBusy, kc.KompressModelNotCached)
    assert isinstance(kc.KompressModelBusy("m"), kc.KompressModelNotCached)


def test_bounded_wait_then_busy(monkeypatch, caplog):
    """A held lock must time out, not hang, and must say so in the log."""
    monkeypatch.setenv(ENV, "0.2")
    holder = threading.Event()

    def hold() -> None:
        kc._kompress_lock.acquire()
        holder.set()
        time.sleep(1.0)
        kc._kompress_lock.release()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holder.wait(5.0)

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger=kc.__name__):
        with pytest.raises(kc.KompressModelBusy):
            with kc._kompress_load_lock("kompress-test-model"):
                pytest.fail("acquired a lock another thread holds")
    elapsed = time.monotonic() - started
    thread.join(5.0)

    assert elapsed < 0.9, f"waited {elapsed:.2f}s, budget was 0.2s"
    assert "event=kompress_load_lock_timeout" in caplog.text


def test_zero_budget_fails_immediately():
    monkeypatch_env = pytest.MonkeyPatch()
    monkeypatch_env.setenv(ENV, "0")
    kc._kompress_lock.acquire()
    try:
        started = time.monotonic()
        with pytest.raises(kc.KompressModelBusy):
            with kc._kompress_load_lock("m"):
                pytest.fail("acquired a held lock with no budget")
        assert time.monotonic() - started < 0.5
    finally:
        kc._kompress_lock.release()
        monkeypatch_env.undo()


def test_waiting_caller_picks_up_the_loaded_entry(monkeypatch):
    """A wait that succeeds must return the loader's model, not a passthrough."""
    monkeypatch.setenv(ENV, "5")
    sentinel = (object(), object(), "onnx")
    model_id = "kompress-wait-wins"

    def slow_loader() -> None:
        kc._kompress_lock.acquire()
        try:
            time.sleep(0.2)
            kc._kompress_cache[model_id] = sentinel
        finally:
            kc._kompress_lock.release()

    thread = threading.Thread(target=slow_loader, daemon=True)
    thread.start()
    try:
        with kc._kompress_load_lock(model_id):
            # The loader finished during our bounded wait, so its entry is here.
            assert kc._kompress_cache[model_id] is sentinel
    finally:
        thread.join(5.0)
        kc._kompress_cache.pop(model_id, None)


def test_load_returns_cached_model_without_waiting(monkeypatch):
    """The cache fast path must not touch the lock budget at all."""
    monkeypatch.setenv(ENV, "0")
    model_id = "kompress-cached-fast-path"
    sentinel = (object(), object(), "onnx")
    kc._kompress_cache[model_id] = sentinel
    try:
        assert kc._load_kompress(model_id) is sentinel
    finally:
        kc._kompress_cache.pop(model_id, None)


def _hold_lock_for(seconds: float) -> threading.Thread:
    holder = threading.Event()

    def hold() -> None:
        kc._kompress_lock.acquire()
        holder.set()
        time.sleep(seconds)
        kc._kompress_lock.release()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holder.wait(5.0)
    return thread


def test_auto_dispatch_spends_one_budget_not_two(monkeypatch, caplog):
    """``auto`` must not retry the second backend on a busy lock.

    With ONNX and PyTorch both available the dispatcher tries ONNX, and a
    ``KompressModelBusy`` from it used to be caught by the ``NotCached`` handler
    and fall through to PyTorch -- which queues on the *same* lock for a second
    full budget. The caller then reported busy twice as late as it was told.
    """
    monkeypatch.setenv(ENV, "0.25")
    monkeypatch.setattr(kc, "_selected_backend", lambda: "auto")
    monkeypatch.setattr(kc, "_is_onnx_available", lambda deadline=None: True)
    monkeypatch.setattr(kc, "_is_pytorch_available", lambda deadline=None: True)
    # The import is not what this test is about, and no backend may do real work.
    monkeypatch.setattr(kc, "_import_auto_tokenizer", lambda model_id, deadline: object())
    monkeypatch.setattr(kc, "_import_ml_stack", lambda model_id, deadline: (object(), object()))
    attempts: list[object] = []

    def pytorch_attempt(*args: object, **kwargs: object) -> None:
        attempts.append(kwargs.get("deadline"))
        raise kc.KompressModelBusy("kompress-auto-one-budget")

    monkeypatch.setattr(kc, "_load_kompress_pytorch", pytorch_attempt)
    thread = _hold_lock_for(1.5)

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger=kc.__name__):
        with pytest.raises(kc.KompressModelBusy):
            kc._load_kompress("kompress-auto-one-budget")
    elapsed = time.monotonic() - started
    thread.join(5.0)

    assert attempts == [], "the dispatcher retried the second backend after a busy lock"
    waits = [r for r in caplog.records if "event=kompress_load_lock_timeout" in r.getMessage()]
    assert len(waits) == 1, f"waited on the lock {len(waits)} times"
    assert elapsed < 0.4, f"waited {elapsed:.2f}s for a 0.25s budget"


class _PausedImport:
    """Publish ``module_name`` and stall inside ``exec_module``.

    importlib puts the module in ``sys.modules`` *before* running its body, so
    "already imported" and "still initialising" look identical from outside; that
    window is where a caller trusting ``sys.modules`` waits out a minute-scale
    ``dlopen`` (#4967). The spec is ours rather than the real package, so the
    import finishes instantly on release and leaves nothing running behind it.

    ``module_name`` is what makes the finding reproducible per dependency: the
    availability probes import ``onnxruntime`` and ``safetensors``/``torch``
    before ``transformers``, so pausing only ``transformers`` hides an unbounded
    first probe behind an already-satisfied one.
    """

    def __init__(self, module_name: str = "transformers", stall_seconds: float = 20.0) -> None:
        self.module_name = module_name
        self.stall_seconds = stall_seconds
        self.entered = threading.Event()
        self.release = threading.Event()
        self._saved_entry: ModuleType | None = None
        self._fake: ModuleType | None = None

    def find_spec(self, fullname, path=None, target=None):  # noqa: D102 - meta_path hook
        if fullname != self.module_name:
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec):  # noqa: D102 - meta_path hook
        return None

    def exec_module(self, module):  # noqa: D102 - meta_path hook
        self.entered.set()
        self.release.wait(self.stall_seconds)
        module.AutoTokenizer = object

    def __enter__(self) -> _PausedImport:
        _drain_import_threads()
        # Whatever was in sys.modules[module_name] belongs to the process, not to
        # this test; it goes back exactly as it was on exit.
        self._saved_entry = sys.modules.pop(self.module_name, None)
        sys.meta_path.insert(0, self)
        self.thread = threading.Thread(target=self._import, daemon=True)
        self.thread.start()
        assert self.entered.wait(20.0), f"{self.module_name} never started initialising"
        return self

    def __exit__(self, *exc: object) -> None:
        self.release.set()
        self.thread.join(20.0)
        # Drain while the finder is still installed: a worker that started behind
        # the stall then resolves against this module instead of loading the real
        # package in the background, which would hold the module lock into the
        # next test.
        _drain_import_threads()
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        # Restore the process's own entry; only drop what this test created.
        entry = sys.modules.pop(self.module_name, None)
        if entry is not self._fake or self._saved_entry is None:
            if self._saved_entry is not None:
                sys.modules[self.module_name] = self._saved_entry

    def _import(self) -> None:
        importlib.import_module(self.module_name)  # stalled inside exec_module
        self.release.wait(self.stall_seconds)


def test_zero_budget_caller_does_not_wait_for_a_cold_transformers_import(monkeypatch, caplog):
    """A busy caller must reach its timeout *before* the import, not after it."""
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setattr(kc, "_selected_backend", lambda: "auto")
    monkeypatch.setattr(kc, "_is_onnx_available", lambda deadline=None: True)
    monkeypatch.setattr(kc, "_is_pytorch_available", lambda deadline=None: True)
    monkeypatch.setattr(
        kc, "_load_kompress_pytorch", lambda *a, **k: pytest.fail("reached a second backend")
    )
    thread = _hold_lock_for(3.0)

    with caplog.at_level(logging.WARNING, logger=kc.__name__):
        with _PausedImport("transformers"):
            started = time.monotonic()
            with pytest.raises(kc.KompressModelBusy):
                kc._load_kompress("kompress-cold-import")
            elapsed = time.monotonic() - started
    thread.join(5.0)

    assert elapsed < 1.0, f"waited {elapsed:.2f}s inside a concurrent import"
    assert any("stage=import" in r.getMessage() for r in caplog.records), caplog.text


@pytest.mark.parametrize("backend", ["onnx", "pytorch"])
def test_deadline_holds_while_transformers_is_still_initialising(monkeypatch, caplog, backend):
    """Busy must be reported *during* the import, for both backends.

    Holding the model lock is what makes the two backends observable as one
    question: if the import is skipped or trusted via ``sys.modules``, the call
    reaches the lock and still returns busy -- after waiting for the paused
    initialisation to finish. The stage in the log is what tells them apart.
    """
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setenv("HEADROOM_KOMPRESS_BACKEND", backend)
    thread = _hold_lock_for(3.0)

    with caplog.at_level(logging.WARNING, logger=kc.__name__):
        with _PausedImport("transformers"):
            started = time.monotonic()
            with pytest.raises(kc.KompressModelBusy):
                kc._load_kompress(f"kompress-initialising-{backend}")
            elapsed = time.monotonic() - started
    thread.join(5.0)

    assert elapsed < 1.0, f"{backend} waited {elapsed:.2f}s for an initialising import"
    assert any("stage=import" in r.getMessage() for r in caplog.records), caplog.text


def test_paused_import_restores_a_primed_sys_modules_entry(monkeypatch):
    """A pre-existing ``transformers`` entry must survive the paused import.

    ``_PausedImport`` temporarily owns ``sys.modules[module_name]`` while it
    stalls the import; when the process already had an entry there (a real import
    in another test, or a sentinel), that object has to come back untouched -- not
    deleted, not replaced by the finder's fake.
    """
    original = ModuleType("transformers")
    original.AutoTokenizer = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", original)
    monkeypatch.setattr(kc, "_selected_backend", lambda: "onnx")
    monkeypatch.setattr(kc, "_is_onnx_available", lambda deadline=None: True)
    monkeypatch.setattr(kc, "_is_pytorch_available", lambda deadline=None: True)
    monkeypatch.setenv(ENV, "0")
    thread = _hold_lock_for(3.0)

    with caplog_v2() as records:
        with _PausedImport("transformers"):
            # While paused, the finder's fake is what a caller sees; the budget
            # must still fire on it rather than trusting the entry.
            assert sys.modules["transformers"] is not original
            with pytest.raises(kc.KompressModelBusy):
                kc._load_kompress("kompress-primed-entry")
        assert sys.modules["transformers"] is original
    thread.join(5.0)

    assert any("stage=import" in r.getMessage() for r in records), records


@contextlib.contextmanager
def caplog_v2():
    """Minimal warning capture: caplog is per-test, this is usable inside a with."""
    import logging as _logging

    records: list[_logging.LogRecord] = []
    handler = _logging.Handler()
    handler.emit = lambda record: records.append(record)  # type: ignore[method-assign]
    logger = _logging.getLogger(kc.__name__)
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(_logging.WARNING)
    try:
        yield records
    finally:
        logger.setLevel(old_level)
        logger.removeHandler(handler)


def test_auto_loader_deadline_covers_unmocked_availability_probes(monkeypatch):
    """The *whole* first probe sits inside the same budget as everything else.

    ``_is_onnx_available``/``_is_pytorch_available`` do a plain inline import of
    their own native dependency before ``transformers``. On a cold process with
    the module paused in ``exec_module`` that inline import waits out the pause
    before the loader ever sees the budget. The dispatcher runs each complete
    probe on the import worker, so a 20 ms budget returns busy while
    initialisation is still paused.
    """
    # The probe pauses inside its first native import, so that dependency has to
    # be importable: a missing onnxruntime resolves the probe to False instead.
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv(ENV, "0.02")
    monkeypatch.setattr(kc, "_selected_backend", lambda: "auto")
    # Deliberately NOT mocking the availability probes: they are the finding.
    monkeypatch.delenv("HEADROOM_KOMPRESS_BACKEND", raising=False)

    with _PausedImport("transformers"):
        started = time.monotonic()
        with pytest.raises(kc.KompressModelBusy):
            kc._load_kompress("kompress-probe-budget")
        elapsed = time.monotonic() - started

    assert elapsed < 0.15, f"waited {elapsed:.3f}s past a 0.02s budget"


@pytest.mark.parametrize(
    ("paused_module", "blocked_imports"),
    [
        ("onnxruntime", ()),
        ("safetensors", ("onnxruntime",)),
        ("torch", ("onnxruntime",)),
    ],
    ids=["onnxruntime-paused", "safetensors-paused", "torch-paused"],
)
def test_auto_loader_reports_busy_while_a_backend_probe_is_paused(
    monkeypatch, paused_module, blocked_imports
):
    """Every dependency inside a probe must sit under the shared deadline.

    The 2026-11-24 finding: with ``transformers`` already loaded, a paused
    ``onnxruntime`` (and then a paused ``safetensors``/``torch``) left the
    20 ms call blocked past 150 ms -- the probe's *first* import was unbounded
    because only the ``transformers`` import had been moved onto the worker.
    With the complete probe on the worker, the default auto loader raises
    :class:`KompressModelBusy` while the initialiser is still paused.

    The two loaders are stubbed so this measures the probe stage only (no model
    download, no session build); the probes stay real, which is the finding.
    """
    # The PyTorch probe imports ``safetensors`` before ``torch``, so that
    # dependency has to resolve for the torch case to reach the paused
    # initialiser at all. A stand-in module keeps this runnable on a minimal
    # install: ``sys.modules["safetensors"] = None`` would make the probe answer
    # False without ever attempting ``torch``, and skipping the case would leave
    # the finding untested wherever safetensors happens to be absent.
    primed = {"safetensors": ModuleType("safetensors")}
    monkeypatch.setenv(ENV, "0.02")
    monkeypatch.setattr(kc, "_selected_backend", lambda: "auto")
    monkeypatch.delenv("HEADROOM_KOMPRESS_BACKEND", raising=False)
    # Reaching a loader at all means a probe answered True instead of reporting
    # contention, so record that as the failure rather than loading anything.
    monkeypatch.setattr(
        kc,
        "_load_kompress_onnx",
        lambda *a, **k: pytest.fail("a probe answered instead of reporting busy"),
    )
    monkeypatch.setattr(
        kc,
        "_load_kompress_pytorch",
        lambda *a, **k: pytest.fail("a probe answered instead of reporting busy"),
    )

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        # Simulates "ONNX not installed" without mocking the probe itself, so the
        # PyTorch probe is genuinely what the dispatcher reaches next.
        if name.split(".")[0] in blocked_imports:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    kc._is_onnx_available.cache_clear()
    kc._is_pytorch_available.cache_clear()
    try:
        sys_modules = {"transformers": ModuleType("transformers"), **primed}
        with patch.dict(sys.modules, sys_modules):
            with patch.object(builtins, "__import__", guarded_import):
                with _PausedImport(paused_module) as paused:
                    started = time.monotonic()
                    with pytest.raises(kc.KompressModelBusy):
                        kc._load_kompress(f"kompress-probe-{paused_module}")
                    elapsed = time.monotonic() - started
                    # The deadline must have fired while the probe's import was
                    # still blocked on the paused initialiser, not on a verdict
                    # that arrived some other way.
                    assert not paused.release.is_set()
                    assert any(
                        worker.is_alive() for worker, _box in kc._inflight_imports.values()
                    ), f"{paused_module}: busy without an import worker still blocked"

        assert elapsed < 0.15, f"{paused_module} waited {elapsed:.3f}s past a 0.02s budget"
    finally:
        kc._is_onnx_available.cache_clear()
        kc._is_pytorch_available.cache_clear()


def test_probe_within_answers_a_memoised_verdict_inside_a_zero_budget():
    """A probe that already has a verdict must not spawn a worker for it.

    The registry never keeps a finished verdict, so the probe's own
    ``lru_cache`` is the only copy. Having
    to start a worker to re-read that cache reported ``KompressModelBusy`` on a
    zero wait budget even though the answer was already available.
    """
    from functools import lru_cache

    calls: list[bool] = []

    @lru_cache(maxsize=1)
    def probe() -> bool:
        calls.append(True)
        return True

    probe()  # fill the memo
    kc._inflight_imports.pop("probe-memoised", None)

    assert kc._probe_within("kompress-memoised", time.monotonic(), "probe-memoised", probe) is True
    assert len(calls) == 1, "the memoised verdict was re-computed on a worker"


def test_probe_cleanup_keeps_a_replacement_worker_for_later_callers():
    """Cleanup must not drop a worker another caller has just installed.

    The popping caller and a concurrent caller both race the registry: the
    second sees the first worker dead and installs a fresh one, and an
    unconditional pop would then delete that live probe, so the next load starts
    yet another one instead of joining it.
    """
    key = "probe-replaced"
    replacement = threading.Thread(target=lambda: None, name="replacement-probe")

    def loader() -> bool:
        # Installed by the worker while the joining caller is still joining.
        kc._inflight_imports[key] = (replacement, {})
        return True

    kc._inflight_imports.pop(key, None)
    try:
        assert kc._import_bounded("kompress-replaced", time.monotonic() + 5, key, loader) is True
        assert kc._inflight_imports.get(key, (None, {}))[0] is replacement, (
            "cleanup removed the replacement probe"
        )
    finally:
        kc._inflight_imports.pop(key, None)


def test_successive_loads_see_the_modules_restored_between_them(monkeypatch):
    """A finished import must not outlive the modules it returned.

    Tests (and anything else) can swap ``torch``/``transformers`` in
    ``sys.modules`` for a single load and restore them afterwards. A registry that
    kept a completed import's value forever handed those temporary doubles to
    every later load instead of the modules actually installed.
    """
    first = (ModuleType("torch"), ModuleType("transformers"))
    second = (ModuleType("torch"), ModuleType("transformers"))
    for _torch_mod, transformers_mod in (first, second):
        transformers_mod.AutoTokenizer = object()

    for torch_mod, transformers_mod in (first, second):
        with patch.dict(sys.modules, {"torch": torch_mod, "transformers": transformers_mod}):
            deadline = time.monotonic() + 5
            torch_seen, tokenizer_seen = kc._import_ml_stack("kompress-successive", deadline)
            assert torch_seen is torch_mod, "a previous load's torch double survived"
            assert tokenizer_seen is transformers_mod.AutoTokenizer
            assert (
                kc._import_auto_tokenizer("kompress-successive", deadline)
                is transformers_mod.AutoTokenizer
            ), "a previous load's AutoTokenizer double survived"


def test_mps_fallback_probe_runs_under_the_shared_deadline(monkeypatch):
    """The ONNX probe in the ``pytorch_mps`` fallback shares the call's budget.

    A failed MPS validation falls back to ONNX CPU, and the availability probe
    it consults imports ``onnxruntime``. Run inline, a paused probe kept a 20 ms
    call blocked past 150 ms.
    """
    monkeypatch.setenv(ENV, "0.02")
    monkeypatch.setattr(kc, "_selected_backend", lambda: "pytorch_mps")
    monkeypatch.setattr(kc, "_kompress_cache", {})
    release = threading.Event()

    def pytorch_loader(model_id, device="auto", **kwargs):
        if device == "mps":
            raise RuntimeError("MPS validation failed")
        pytest.fail("fell back to PyTorch CPU instead of reporting busy")

    def paused_probe() -> bool:
        release.wait(5)
        return True

    monkeypatch.setattr(kc, "_load_kompress_pytorch", pytorch_loader)
    monkeypatch.setattr(kc, "_is_onnx_available", paused_probe)
    monkeypatch.setattr(
        kc, "_load_kompress_onnx", lambda *a, **k: pytest.fail("the paused probe answered")
    )
    try:
        started = time.monotonic()
        with pytest.raises(kc.KompressModelBusy):
            kc._load_kompress("kompress-mps-probe")
        elapsed = time.monotonic() - started
        assert not release.is_set()
    finally:
        release.set()
    assert elapsed < 0.15, f"waited {elapsed:.3f}s past a 0.02s budget"


def test_zero_budget_load_reaches_the_free_lock_once_modules_are_imported(monkeypatch):
    """Zero-wait mode waits for nothing -- including an import with nothing to do.

    The load lock is free and ``torch``/``transformers`` are already imported, so
    a zero budget must still reach model construction. Routing the ready stack
    through the import worker made that depend on thread scheduling: the
    caller's non-blocking join sees the freshly started worker alive and reports
    ``stage=import`` busy before construction.
    """
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setenv("HEADROOM_KOMPRESS_BACKEND", "pytorch")
    monkeypatch.setattr(kc, "_kompress_cache", {})

    spawned: list[str] = []

    class _SpyRegistry(dict):
        def __setitem__(self, key, value):
            spawned.append(key)
            super().__setitem__(key, value)

    monkeypatch.setattr(kc, "_inflight_imports", _SpyRegistry())

    torch_mod = ModuleType("torch")
    transformers_mod = ModuleType("transformers")
    transformers_mod.AutoTokenizer = object()
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)

    class _ReachedModelConstruction(RuntimeError):
        pass

    def _construct() -> None:
        raise _ReachedModelConstruction

    monkeypatch.setattr(kc, "_get_model_class", _construct)

    with pytest.raises(_ReachedModelConstruction):
        kc._load_kompress("kompress-ready-modules")
    assert not spawned, "a ready import was still handed to a worker"


def test_lazy_tokenizer_import_still_runs_under_the_deadline(monkeypatch):
    """``transformers`` being imported does not make ``AutoTokenizer`` cheap.

    ``transformers`` is a lazy module: ``AutoTokenizer`` is served by its module
    ``__getattr__``, which imports a submodule on first touch. A fast path keyed
    on the top-level module walked straight past a zero budget and blocked in the
    caller until that submodule import finished.
    """
    monkeypatch.setenv(ENV, "0")
    monkeypatch.setenv("HEADROOM_KOMPRESS_BACKEND", "pytorch")
    monkeypatch.setattr(kc, "_kompress_cache", {})

    torch_mod = ModuleType("torch")
    transformers_mod = ModuleType("transformers")

    def _lazy_attribute(name: str) -> object:
        time.sleep(1.0)  # stands in for the submodule import behind the attribute
        return object

    transformers_mod.__dict__["__getattr__"] = _lazy_attribute
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setattr(kc, "_get_model_class", lambda: pytest.fail("reached model construction"))

    started = time.monotonic()
    with pytest.raises(kc.KompressModelBusy):
        kc._load_kompress("kompress-lazy-tokenizer")
    elapsed = time.monotonic() - started
    assert elapsed < 0.3, f"waited {elapsed:.2f}s in a 0s-budget load"
