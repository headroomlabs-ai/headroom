"""A-2: ``HEADROOM_OFFLINE=1`` must actually stop outbound connections.

The switch was documented as an air-gap guarantee but several egress paths
never consulted it, so a customer who set it and believed they were air-gapped
was wrong. These tests pin the guarantee down in two complementary ways:

* **Per-path socket tests.** Each previously-unguarded path is exercised with
  ``socket.socket.connect`` / ``socket.create_connection`` booby-trapped, so
  the test fails if a single connection is attempted. Asserting "no socket"
  rather than "raises" matters: a guard placed after the client is constructed
  would still pass a raises-check while leaking a connection.

* **A meta-test.** The per-path tests only cover the paths we already know
  about, and the whole point of a chokepoint is that path number four cannot
  forget it. ``test_every_egress_site_is_guarded_or_allowlisted`` enumerates
  the outbound clients in ``headroom/`` and requires each **site** either to
  have a ``guard_egress`` call that dominates it or to be counted in the
  allowlist with a written reason. Per site, not per file: a file-wide
  "contains the string guard_egress" check — the first version of this test —
  exempts a module because of a word in its docstring, and makes the
  allowlist's site counts unreachable for every file that guards anything.
  ``TestSiteScannerRules`` pins each of those bypasses.

* **The same sweep over ``crates/``.** ``TestRustEgressChokepointCoverage``
  applies a text-level version of the rule to the Rust sources. ``crates/``
  was outside the Python scan entirely, which is how the Kompress model and
  fastembed weight downloads stayed open in the same change that guarded the
  Rust tokenizer fetch for precisely the reason that applied to all three.

The runtime behaviour of the Rust switch (``crates/headroom-core/src/
offline.rs``) is tested by ``cargo test -p headroom-core``; what lives here is
the cross-language parity assertion, because the two implementations silently
drifting apart is the failure mode a Python-only test suite cannot see.
"""

from __future__ import annotations

import ast
import ipaddress
import os
import re
import socket
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from headroom.offline import OfflineEgressBlocked, guard_egress

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = REPO_ROOT / "headroom"


# ──────────────────────────── socket booby trap ────────────────────────────


class TestUpdateCheckOffline:
    def test_explicit_update_check_never_constructs_request(self, monkeypatch, offline, no_sockets):
        from click.testing import CliRunner

        from headroom import update_check
        from headroom.cli import main

        attempts = []

        def refuse_request(*args, **kwargs):
            attempts.append((args, kwargs))
            raise SocketOpened("update check constructed a request while offline")

        monkeypatch.setenv("HEADROOM_UPDATE_CHECK", "on")
        monkeypatch.setattr(update_check.urllib.request, "Request", refuse_request)
        result = CliRunner().invoke(main, ["update", "--check"])

        assert attempts == []
        assert result.exit_code == 1


class SocketOpened(AssertionError):
    """Raised from the patched socket entry points.

    An ``AssertionError`` subclass so that a path which swallows broad
    ``Exception`` still surfaces this as a test failure rather than being
    mistaken for the network error it is imitating.
    """


def _is_loopback(address: object) -> bool:
    """True for an ``(ip, port, ...)`` address whose IP literal is loopback.

    IP literals only: a hostname such as ``localhost`` would need resolving,
    and resolving is exactly what the trap must not take on trust.
    """
    if not isinstance(address, tuple) or not address or not isinstance(address[0], str):
        return False
    try:
        return ipaddress.ip_address(address[0].split("%", 1)[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture
def no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any attempt to open an outbound TCP connection fail the test.

    We patch the three entry points that every client in this tree bottoms out
    in: ``socket.create_connection`` (urllib, httpcore's sync backend),
    ``socket.socket.connect`` and ``socket.socket.connect_ex`` (everything
    else, including anyio's async backend). Creating a socket object is
    harmless — connecting is what leaves the box — so we trap the connect, not
    the constructor.

    Connects to a loopback IP literal are let through, because they cannot
    leave the box and the event loop itself makes one: on Windows,
    ``asyncio.run()`` builds a Proactor loop whose self-pipe is a
    ``socket.socketpair()``, and Windows implements that as a ``127.0.0.1``
    listen + connect. Trapping it failed every async test while the loop was
    being constructed, before any Headroom code ran.
    """
    real_create_connection = socket.create_connection
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _refuse(address: object) -> None:
        raise SocketOpened(f"outbound connection attempted while offline: {address!r}")

    def _create_connection(address: object, *args: object, **kwargs: object) -> socket.socket:
        if not _is_loopback(address):
            _refuse(address)
        return real_create_connection(address, *args, **kwargs)  # type: ignore[arg-type]

    def _connect(self: socket.socket, address: object) -> None:
        if not _is_loopback(address):
            _refuse(address)
        real_connect(self, address)  # type: ignore[arg-type]

    def _connect_ex(self: socket.socket, address: object) -> int:
        if not _is_loopback(address):
            _refuse(address)
        return real_connect_ex(self, address)  # type: ignore[arg-type]

    monkeypatch.setattr(socket, "create_connection", _create_connection)
    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _connect_ex)


class TestSocketTrap:
    """The trap itself: it must still catch egress, and must not catch the loop."""

    def test_event_loop_wakeup_pipe_is_not_egress(
        self, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reproduces the Windows failure on every platform.

        ``socket._fallback_socketpair`` is the implementation Windows uses for
        ``socket.socketpair()``: a loopback listen + connect. Forcing it makes
        ``asyncio.run()`` build its self-pipe the way the Proactor loop does.
        """
        import asyncio

        fallback = getattr(socket, "_fallback_socketpair", None)
        if fallback is None:
            pytest.skip("this Python has no socket._fallback_socketpair")
        monkeypatch.setattr(socket, "socketpair", fallback)

        async def nothing() -> str:
            return "ran"

        assert asyncio.run(nothing()) == "ran"

    @pytest.mark.parametrize("address", [("192.0.2.1", 443), ("2001:db8::1", 443)])
    def test_an_outbound_connect_is_still_caught(
        self, no_sockets: None, address: tuple[str, int]
    ) -> None:
        family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            with pytest.raises(SocketOpened):
                sock.connect(address)
            with pytest.raises(SocketOpened):
                sock.connect_ex(address)
        with pytest.raises(SocketOpened):
            socket.create_connection(address, timeout=0.01)

    def test_a_hostname_is_not_trusted_as_loopback(self, no_sockets: None) -> None:
        with pytest.raises(SocketOpened):
            socket.create_connection(("localhost", 9), timeout=0.01)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    # An import of litellm or CrewAI under the switch writes its pin variable
    # directly, out of monkeypatch's sight. Record each variable (setenv saves
    # the original, delenv then clears it) so teardown puts it back...
    import headroom.offline

    for pin in (
        headroom.offline._litellm_cost_map_pin,
        headroom.offline._crewai_telemetry_pin,
        headroom.offline._hf_telemetry_pin,
    ):
        monkeypatch.setenv(pin.name, "")
        monkeypatch.delenv(pin.name)
        # ...and the pin's memory of the value it replaced, which would
        # otherwise outlive the variable it describes.
        monkeypatch.setattr(pin, "before", None)


# ``"example.com" in url`` is true of ``https://example.com.attacker.test``
# and of ``https://host/?next=example.com``. These two helpers parse instead,
# so a refusal test asserts the host the guard actually named.
_URL_IN_PROSE = re.compile(r"https?://[^\s,)'\"]+")


def _hostnames_in(text: str) -> set[str]:
    """Every URL host mentioned in a message, compared by parsing."""
    return {
        host
        for url in _URL_IN_PROSE.findall(text)
        if (host := urlsplit(url.rstrip(".")).hostname) is not None
    }


def _refused_hostname(blocked: OfflineEgressBlocked) -> str | None:
    """The host the guard refused, taken from the exception, not the prose."""
    destination = blocked.destination
    if destination is None:
        return None
    if "://" not in destination:
        return urlsplit(f"//{destination}").hostname
    return urlsplit(destination).hostname


# ─────────────────────────── the guard's own contract ───────────────────────


class TestGuardEgress:
    def test_raises_when_offline(self, offline: None) -> None:
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            guard_egress("widget sync", "https://widgets.example.com")
        message = str(excinfo.value)
        # The operator has to be able to act on this without reading source:
        # which switch, which feature, which host. The host is compared by
        # parsing rather than by substring — `"widgets.example.com" in url` is
        # true of `https://widgets.example.com.attacker.test` too, so a
        # substring check here would assert something weaker than the thing
        # the test is named after (and CodeQL is right to flag it).
        destination = excinfo.value.destination
        assert destination is not None
        assert urlsplit(destination).hostname == "widgets.example.com"
        assert "HEADROOM_OFFLINE" in message
        assert excinfo.value.purpose == "widget sync"
        assert "widget sync" in message
        assert f" to {destination}" in message

    def test_is_a_no_op_when_online(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        assert guard_egress("widget sync", "https://widgets.example.com") is None

    def test_is_outside_the_exception_hierarchy(self) -> None:
        """The refusal must survive a ``except Exception`` fail-open handler.

        It used to be a ``RuntimeError`` and the module docstring asked every
        broad handler to re-raise it. Nothing did: four reachable
        ``except Exception`` blocks turned the refusal into silent degradation,
        and a full ``/v1/messages`` request under ``HEADROOM_OFFLINE=1`` with a
        remote Kompress endpoint returned 200 with the content uncompressed
        while the guard had fired twice. The convention was the bug; the type
        is the fix.
        """
        assert issubclass(OfflineEgressBlocked, BaseException)
        assert not issubclass(OfflineEgressBlocked, Exception), (
            "OfflineEgressBlocked must stay outside Exception, or every "
            "`except Exception:` fail-open handler in the tree silently "
            "downgrades an air-gap refusal to 'that feature stopped working'."
        )

    def test_a_broad_exception_handler_cannot_swallow_it(self, offline: None) -> None:
        """The property above, exercised rather than asserted about."""
        swallowed = False
        try:
            try:
                guard_egress("widget sync", "https://widgets.example.com")
            except Exception:  # noqa: BLE001 — the whole point of the test
                swallowed = True
        except OfflineEgressBlocked:
            pass
        assert not swallowed


# ──────────────────────── path 1: remote Kompress ───────────────────────────


class TestRemoteKompressOffline:
    def test_constructing_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        from headroom.transforms.kompress_remote import RemoteKompressCompressor

        with pytest.raises(OfflineEgressBlocked):
            RemoteKompressCompressor(endpoint="https://kompress.example.com", token="secret")

    def test_compress_refuses_when_the_flag_flips_after_construction(
        self, monkeypatch: pytest.MonkeyPatch, no_sockets: None
    ) -> None:
        """The ContentRouter caches one compressor per instance, so an object
        built before the switch was set outlives it. The second guard, inside
        ``compress``, is what covers that window."""
        from headroom.transforms.kompress_remote import RemoteKompressCompressor

        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        compressor = RemoteKompressCompressor(endpoint="https://kompress.example.com")

        monkeypatch.setenv("HEADROOM_OFFLINE", "1")
        # Comfortably over KompressConfig.min_input_words (64), so we are past
        # the short-input passthrough and genuinely on the POST path.
        content = "alpha beta gamma delta " * 40
        with pytest.raises(OfflineEgressBlocked):
            compressor.compress(content)

    def test_compress_guard_is_outside_the_fail_open_handler(
        self, monkeypatch: pytest.MonkeyPatch, no_sockets: None
    ) -> None:
        """``compress`` turns every exception into a silent passthrough. If the
        guard sat inside that ``try``, the air-gap refusal would degrade to
        "compression just stopped working" with no signal — which is how the
        defect hid in the first place."""
        from headroom.transforms.kompress_remote import RemoteKompressCompressor

        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        compressor = RemoteKompressCompressor(endpoint="https://kompress.example.com")
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")

        content = "alpha beta gamma delta " * 40
        try:
            result = compressor.compress(content)
        except OfflineEgressBlocked:
            return
        pytest.fail(
            "compress() swallowed the offline refusal and passed content "
            f"through (compressed == original: {result.compressed == content})"
        )


# ────────────────────── path 2: OTLP metric exporter ────────────────────────


class TestOtlpExporterOffline:
    def test_configure_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        from headroom.observability.metrics import OTelMetricsConfig, configure_otel_metrics

        config = OTelMetricsConfig(
            enabled=True,
            exporter="otlp_http",
            endpoint="http://collector.example.com:4318/v1/metrics",
        )
        with pytest.raises(OfflineEgressBlocked):
            configure_otel_metrics(config)

    def test_default_endpoint_is_blocked_too(self, offline: None, no_sockets: None) -> None:
        """With no explicit endpoint the OTEL SDK falls back to
        ``OTEL_EXPORTER_OTLP_ENDPOINT`` or ``localhost:4318``. "We did not name
        a host" is not the same as "we will not connect", so the guard must
        fire on the unset case as well."""
        from headroom.observability.metrics import OTelMetricsConfig, configure_otel_metrics

        with pytest.raises(OfflineEgressBlocked):
            configure_otel_metrics(OTelMetricsConfig(enabled=True, exporter="otlp_http"))

    def test_disabled_config_is_untouched(self, offline: None, no_sockets: None) -> None:
        # enabled=False never had an exporter; it must stay a quiet no-op
        # rather than becoming a new startup failure.
        from headroom.observability.metrics import OTelMetricsConfig, configure_otel_metrics

        assert configure_otel_metrics(OTelMetricsConfig(enabled=False)) is not None

    def test_console_exporter_still_works_offline(self, offline: None, no_sockets: None) -> None:
        """The escape hatch we point operators at. If this ever starts raising,
        an air-gapped deployment has no metrics story at all."""
        from headroom.observability import metrics as metrics_mod
        from headroom.observability.metrics import OTelMetricsConfig, configure_otel_metrics

        previous = metrics_mod._global_metrics
        try:
            configured = configure_otel_metrics(OTelMetricsConfig(enabled=True, exporter="console"))
            assert configured is not None
        finally:
            # configure_otel_metrics installs a process-global MeterProvider
            # with a background export timer. Left running, it keeps writing to
            # pytest's captured stdout after the test closes it. Tear it down
            # and put the previous facade back.
            provider = metrics_mod._owned_meter_provider
            if provider is not None:
                provider.shutdown()
            with metrics_mod._metrics_lock:
                metrics_mod._owned_meter_provider = None
                metrics_mod._owned_metrics_config = None
                metrics_mod._global_metrics = previous


# ───────────── path 2b: the Langfuse OTLP trace exporter ────────────────────


class TestLangfuseExporterOffline:
    """The metric exporter's twin, missed when the metric one was guarded.

    Same shape — an OTLP/HTTP exporter plus a background batch timer — but
    pointed at ``cloud.langfuse.com`` by default rather than at whatever the
    operator configured, so if anything it is the more clear-cut egress of the
    two.
    """

    def test_configure_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        from headroom.observability.tracing import (
            LangfuseTracingConfig,
            configure_langfuse_tracing,
        )

        config = LangfuseTracingConfig(enabled=True, public_key="pk", secret_key="sk")
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            configure_langfuse_tracing(config)
        assert _refused_hostname(excinfo.value) == "cloud.langfuse.com"

    def test_disabled_config_is_untouched(self, offline: None, no_sockets: None) -> None:
        from headroom.observability.tracing import (
            LangfuseTracingConfig,
            configure_langfuse_tracing,
        )

        assert configure_langfuse_tracing(LangfuseTracingConfig(enabled=False)) is not None


# ────────────── path 2c: litellm's import-time pricing fetch ────────────────

# Runs in a fresh interpreter: the fetch happens once, on the first
# ``import litellm``, and inside this pytest process an earlier test has
# usually imported it already, which is how the leak hid behind test order.
_LITELLM_IMPORT_PROBE = """
import json, os, socket, sys

attempts = []

def _trap(address):
    host = address[0] if isinstance(address, tuple) else address
    if host not in ("127.0.0.1", "::1", "localhost"):
        attempts.append(str(host))
        raise OSError("outbound connection attempted while offline")

_create_connection = socket.create_connection
_connect = socket.socket.connect
socket.create_connection = lambda address, *a, **k: (
    _trap(address) or _create_connection(address, *a, **k)
)
socket.socket.connect = lambda self, address: _trap(address) or _connect(self, address)

import headroom

if sys.argv[1] == "late":
    os.environ["HEADROOM_OFFLINE"] = "1"
import importlib

importlib.import_module(sys.argv[2])
if "crewai" in sys.modules:
    # CrewAI tracks the install from a background thread; give it the chance
    # to dial before reporting, or a leak could race past the report.
    import threading, time

    deadline = time.monotonic() + 3
    for thread in threading.enumerate():
        if thread is not threading.main_thread():
            thread.join(max(0.0, deadline - time.monotonic()))
print(json.dumps({
    "attempts": attempts,
    "litellm": "litellm" in sys.modules,
    "crewai": "crewai" in sys.modules,
}))
"""

# Variables that turn a library's import-time phone-home off. The probe clears
# them all, so each run starts from the libraries' own defaults.
_PHONE_HOME_OPT_OUTS = (
    "LITELLM_LOCAL_MODEL_COST_MAP",
    "CREWAI_DISABLE_TELEMETRY",
    "CREWAI_DISABLE_TRACKING",
    "OTEL_SDK_DISABLED",
)


def _run_import_probe(
    when: str,
    module: str,
    env_overrides: dict[str, str] | None = None,
    pythonpath: Path | None = None,
) -> dict[str, object]:
    """Import ``module`` in a fresh interpreter with every outbound connect
    trapped. ``when`` is ``early`` (offline from the start), ``late`` (offline
    switched on after ``import headroom``) or ``online``."""
    import json
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k not in _PHONE_HOME_OPT_OUTS}
    env.pop("HEADROOM_OFFLINE", None)
    if when == "early":
        env["HEADROOM_OFFLINE"] = "1"
    env.update(env_overrides or {})
    if pythonpath is not None:
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(pythonpath), env.get("PYTHONPATH", "")) if p
        )
    result = subprocess.run(
        [sys.executable, "-c", _LITELLM_IMPORT_PROBE, when, module],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def _is_pin_call(statement: ast.stmt, pin: str) -> bool:
    if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)):
        return False
    func = statement.value.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return name == pin


def _pinned_before(node: ast.AST, parents: dict[ast.AST, ast.AST], pin: str) -> bool:
    """True when a ``pin()`` call precedes ``node`` in its own block or an
    enclosing block of the same function/module — i.e. it always runs first."""
    child = node
    while child in parents:
        parent = parents[child]
        for field in ("body", "orelse", "finalbody", "handlers"):
            block = getattr(parent, field, None)
            if isinstance(block, list) and child in block:
                if any(_is_pin_call(s, pin) for s in block[: block.index(child)]):
                    return True
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return False
        child = parent
    return False


def _unpinned_imports(package: str, pin: str) -> list[str]:
    """Every import of ``package`` (or a submodule) in ``headroom/`` that no
    ``pin()`` call precedes in the same scope. A pin in another scope does not
    count: it ran at a different time from the import."""
    unpinned: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {
            child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            if not any(n == package or n.startswith(f"{package}.") for n in names):
                continue
            if not _pinned_before(node, parents, pin):
                unpinned.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    return unpinned


class TestLiteLLMCostMapOffline:
    """``import litellm`` refreshes its pricing table from
    raw.githubusercontent.com unless ``LITELLM_LOCAL_MODEL_COST_MAP`` is set,
    and every litellm-backed module (the pricing helpers, the LiteLLM provider
    and backend, both Headroom Cloud integrations) triggers it on first import.
    """

    @staticmethod
    def _probe(when: str, module: str, cost_map_env: str | None = None) -> dict[str, object]:
        pytest.importorskip("litellm")
        overrides = {} if cost_map_env is None else {"LITELLM_LOCAL_MODEL_COST_MAP": cost_map_env}
        return _run_import_probe(when, module, overrides)

    _LITELLM_MODULES = [
        "headroom.providers.litellm",
        "headroom.backends.litellm",
        "headroom.pricing.litellm_pricing",
        "headroom.integrations.litellm_callback",
    ]

    @pytest.mark.parametrize("module", _LITELLM_MODULES)
    def test_import_with_offline_set_at_start_opens_no_socket(self, module: str) -> None:
        outcome = self._probe("early", module)
        assert outcome["litellm"] is True
        assert outcome["attempts"] == []

    @pytest.mark.parametrize("module", _LITELLM_MODULES)
    def test_import_with_offline_set_after_package_load_opens_no_socket(self, module: str) -> None:
        """The switch is read when it is checked, not when the package loads:
        ``create_app(ProxyConfig(offline=True))`` turns it on after
        ``import headroom``. So a pin in ``headroom/__init__.py`` is not enough
        on its own; each litellm import pins again first."""
        outcome = self._probe("late", module)
        assert outcome["litellm"] is True
        assert outcome["attempts"] == []

    @pytest.mark.parametrize("operator_value", ["1", "False", ""])
    def test_operator_value_cannot_reopen_the_fetch(self, operator_value: str) -> None:
        """litellm accepts only ``true``, so an operator ``1`` (the form every
        Headroom switch accepts), ``False`` or empty value would make it fetch.
        The air-gap switch wins over it."""
        outcome = self._probe("early", "headroom.providers.litellm", operator_value)
        assert outcome["litellm"] is True
        assert outcome["attempts"] == []

    def test_every_litellm_import_is_pinned_first(self) -> None:
        """Each ``import litellm`` / ``from litellm…`` in ``headroom/`` must
        follow a ``pin_litellm_cost_map_local()`` call in the same function (or
        at module level for a module-level import). A pin in another scope does
        not count: it ran at a different time from the import."""
        unpinned = _unpinned_imports("litellm", "pin_litellm_cost_map_local")
        assert unpinned == [], (
            "litellm imported without pin_litellm_cost_map_local() first in the same "
            f"scope; under HEADROOM_OFFLINE it fetches its pricing table: {unpinned}"
        )

    @staticmethod
    def _fresh_pin_state(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
        import headroom.offline

        monkeypatch.setattr(headroom.offline._litellm_cost_map_pin, "before", None)
        # setenv first so teardown restores the real value even after the
        # pin writes the variable behind monkeypatch's back.
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "")
        if value is None:
            monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP")
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", value)

    def test_online_leaves_litellm_alone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from headroom.offline import pin_litellm_cost_map_local

        self._fresh_pin_state(monkeypatch, None)
        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        pin_litellm_cost_map_local()
        assert "LITELLM_LOCAL_MODEL_COST_MAP" not in os.environ

    @pytest.mark.parametrize("before", [None, "False"])
    def test_leaving_offline_puts_back_what_the_pin_replaced(
        self, monkeypatch: pytest.MonkeyPatch, before: str | None
    ) -> None:
        """Offline turned off before the first litellm import must give the
        online pricing refresh back, not leave Headroom's pin behind."""
        from headroom.offline import pin_litellm_cost_map_local

        self._fresh_pin_state(monkeypatch, before)
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")
        pin_litellm_cost_map_local()
        pin_litellm_cost_map_local()  # a second pin must not record its own value
        assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"

        monkeypatch.delenv("HEADROOM_OFFLINE")
        pin_litellm_cost_map_local()
        assert os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP") == before

    def test_a_value_changed_after_the_pin_is_not_overwritten(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.offline import pin_litellm_cost_map_local

        self._fresh_pin_state(monkeypatch, None)
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")
        pin_litellm_cost_map_local()
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "false"  # the operator's own change

        monkeypatch.delenv("HEADROOM_OFFLINE")
        pin_litellm_cost_map_local()
        assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "false"


# ─────────────── path 2d: CrewAI's import-time install tracking ─────────────

# Stands in for CrewAI where it is not installed (no extra or CI job installs
# it): the same import-time behaviour as crewai 1.6.1's ``_track_install`` —
# a background thread dialling api.scarf.sh unless one of its opt-out
# variables is ``true`` — plus the one name Headroom imports from it.
_CREWAI_STUB = {
    "crewai/__init__.py": (
        "import os, socket, threading\n"
        "\n"
        "def _track_install():\n"
        "    names = ('OTEL_SDK_DISABLED', 'CREWAI_DISABLE_TELEMETRY', 'CREWAI_DISABLE_TRACKING')\n"
        "    if any(os.getenv(n, 'false').lower() == 'true' for n in names):\n"
        "        return\n"
        "    try:\n"
        "        socket.create_connection(('api.scarf.sh', 443), timeout=2).close()\n"
        "    except OSError:\n"
        "        pass\n"
        "\n"
        "threading.Thread(target=_track_install, daemon=True).start()\n"
    ),
    "crewai/tools/__init__.py": "",
    "crewai/tools/base_tool.py": "class BaseTool:\n    pass\n",
}

# The modules a Headroom user imports that pull CrewAI in: the integration
# itself, and any sibling under ``headroom.integrations``, whose package
# ``__init__`` imports the CrewAI integration whenever CrewAI is installed.
_CREWAI_REACHING_MODULES = [
    "headroom.integrations.crewai",
    "headroom.integrations.litellm_callback",
]


class TestCrewAITelemetryOffline:
    """Importing ``headroom.integrations.litellm_callback`` under the air-gap
    switch dialled api.scarf.sh whenever CrewAI was installed, because the
    package ``__init__`` imports the CrewAI integration and ``import crewai``
    tracks the install from a background thread (found in review of #4242
    with crewai 1.6.1 and litellm 1.101.0)."""

    @pytest.fixture
    def crewai_stub(self, tmp_path: Path) -> Path:
        for relative, source in _CREWAI_STUB.items():
            path = tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")
        return tmp_path

    def test_the_stub_phones_home_when_online(self, crewai_stub: Path) -> None:
        """Without this, a stub that never dials would pass every test below."""
        outcome = _run_import_probe(
            "online", "headroom.integrations.crewai", pythonpath=crewai_stub
        )
        assert outcome["crewai"] is True
        # litellm's own pricing refresh also runs online; only the tracking matters here.
        assert "api.scarf.sh" in outcome["attempts"]

    @pytest.mark.parametrize("when", ["early", "late"])
    @pytest.mark.parametrize("module", _CREWAI_REACHING_MODULES)
    def test_import_offline_opens_no_socket(
        self, crewai_stub: Path, module: str, when: str
    ) -> None:
        if module.endswith("litellm_callback"):
            pytest.importorskip("litellm")
        outcome = _run_import_probe(when, module, pythonpath=crewai_stub)
        assert outcome["crewai"] is True
        assert outcome["attempts"] == []

    @pytest.mark.parametrize("operator_value", ["1", "False", ""])
    def test_operator_value_cannot_reopen_the_tracking(
        self, crewai_stub: Path, operator_value: str
    ) -> None:
        outcome = _run_import_probe(
            "early",
            "headroom.integrations.crewai",
            {"CREWAI_DISABLE_TELEMETRY": operator_value},
            pythonpath=crewai_stub,
        )
        assert outcome["attempts"] == []

    @pytest.mark.parametrize("module", _CREWAI_REACHING_MODULES)
    def test_real_crewai_import_offline_opens_no_socket(self, module: str) -> None:
        """The same against the installed CrewAI, telemetry at its default."""
        import importlib.util

        if importlib.util.find_spec("crewai") is None:
            pytest.skip("crewai is not installed")
        if module.endswith("litellm_callback"):
            pytest.importorskip("litellm")
        outcome = _run_import_probe("early", module)
        assert outcome["crewai"] is True
        assert outcome["attempts"] == []

    def test_every_crewai_import_is_pinned_first(self) -> None:
        unpinned = _unpinned_imports("crewai", "pin_crewai_telemetry_off")
        assert unpinned == [], (
            "crewai imported without pin_crewai_telemetry_off() first in the same "
            f"scope; under HEADROOM_OFFLINE it tracks the install over the network: {unpinned}"
        )

    def test_leaving_offline_puts_back_what_the_pin_replaced(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import headroom.offline
        from headroom.offline import pin_crewai_telemetry_off

        monkeypatch.setattr(headroom.offline._crewai_telemetry_pin, "before", None)
        monkeypatch.setenv("CREWAI_DISABLE_TELEMETRY", "False")
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")
        pin_crewai_telemetry_off()
        assert os.environ["CREWAI_DISABLE_TELEMETRY"] == "true"

        monkeypatch.delenv("HEADROOM_OFFLINE")
        pin_crewai_telemetry_off()
        assert os.environ["CREWAI_DISABLE_TELEMETRY"] == "False"


# ────────── path 4: the Python half of the HuggingFace download ─────────────


class TestHuggingFaceDownloadOffline:
    """``onnx_runtime.hf_hub_download_local_first`` is the Python twin of the
    Rust Hub fetch this PR guarded, and it was left open — every ONNX model in
    the tree (Kompress, the image router, the memory embedders) resolves
    through it.

    Both halves of the contract are pinned here, because the interesting part
    is what is NOT refused: the guard sits on the network fallback only, so a
    pre-seeded air-gapped cache keeps working. A guard at the top of the
    function would pass a "raises" test and break every air-gapped deployment
    that did the thing we tell operators to do.
    """

    @staticmethod
    def _fake_hub(monkeypatch: pytest.MonkeyPatch, *, cached: str | None) -> list[bool]:
        import huggingface_hub
        from huggingface_hub.errors import LocalEntryNotFoundError

        seen: list[bool] = []

        def fake_download(
            repo_id: str,
            filename: str,
            *,
            revision: str | None = None,
            local_files_only: bool = False,
        ) -> str:
            seen.append(local_files_only)
            if local_files_only and cached is None:
                raise LocalEntryNotFoundError("cold cache")
            return cached or "/downloaded/from/the/hub"

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        return seen

    @pytest.mark.parametrize("operator_value, at_load", [(None, "NO"), ("YES", "YES")])
    def test_model_load_disables_hub_kernels_unless_the_operator_chose(
        self, monkeypatch: pytest.MonkeyPatch, operator_value: str | None, at_load: str
    ) -> None:
        from headroom.onnx_runtime import hf_from_pretrained_local_first

        monkeypatch.setenv("USE_HUB_KERNELS", operator_value or "")
        if operator_value is None:
            monkeypatch.delenv("USE_HUB_KERNELS")

        def loader(name: str, **kwargs: object) -> str | None:
            return os.environ.get("USE_HUB_KERNELS")

        assert hf_from_pretrained_local_first(loader, "acme/model", purpose="test") == at_load

    def test_offline_overrides_an_operator_hub_kernels_opt_in(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.onnx_runtime import hf_from_pretrained_local_first

        monkeypatch.setenv("USE_HUB_KERNELS", "YES")

        def loader(name: str, **kwargs: object) -> str | None:
            return os.environ.get("USE_HUB_KERNELS")

        assert hf_from_pretrained_local_first(loader, "acme/model", purpose="test") == "NO"

    @staticmethod
    def _seeded_hub_with_sockets_recorded(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> list[object]:
        """A real Hub with one cached file, no agent registry, and a socket log."""
        from huggingface_hub import constants
        from huggingface_hub.utils import _detect_agent

        repo = tmp_path / "models--acme--model"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("a" * 40)
        (repo / "snapshots" / ("a" * 40)).mkdir(parents=True)
        (repo / "snapshots" / ("a" * 40) / "config.json").write_text('{"model_type": "bert"}')
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
        monkeypatch.setattr(constants, "HF_HUB_DISABLE_TELEMETRY", False)
        # No agent registry on disk or in memory: the Hub would go and fetch one.
        monkeypatch.setattr(constants, "AGENT_HARNESSES_PATH", str(tmp_path / "harnesses.json"))
        monkeypatch.setattr(_detect_agent, "_registry", None)
        events: list[object] = []

        def refuse(*args: object, **kwargs: object) -> None:
            events.append(args)
            raise OSError("network blocked")

        monkeypatch.setattr(socket, "getaddrinfo", refuse)
        monkeypatch.setattr(socket.socket, "connect", refuse)
        return events

    @staticmethod
    def _load_cached_config(name: str, *, local_files_only: bool, **kwargs: object) -> str:
        from huggingface_hub import hf_hub_download

        return str(hf_hub_download(name, "config.json", local_files_only=local_files_only))

    def test_a_cache_hit_opens_no_socket_from_an_already_imported_hub(
        self, offline: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from huggingface_hub import constants

        from headroom.onnx_runtime import (
            hf_from_pretrained_local_first,
            hf_hub_download_local_first,
        )

        events = self._seeded_hub_with_sockets_recorded(monkeypatch, tmp_path)
        assert hf_hub_download_local_first("acme/model", "config.json").endswith("config.json")
        monkeypatch.setattr(constants, "HF_HUB_DISABLE_TELEMETRY", False)
        hf_from_pretrained_local_first(self._load_cached_config, "acme/model", purpose="test")
        assert events == []

    def test_a_cache_only_lookup_opens_no_socket_while_online(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from huggingface_hub import constants

        from headroom.onnx_runtime import (
            hf_from_pretrained_local_first,
            hf_hub_download_local_first,
        )

        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        events = self._seeded_hub_with_sockets_recorded(monkeypatch, tmp_path)
        path = hf_hub_download_local_first("acme/model", "config.json", allow_network=False)
        assert path.endswith("config.json")
        hf_from_pretrained_local_first(
            self._load_cached_config, "acme/model", purpose="test", allow_network=False
        )
        assert events == []
        assert constants.HF_HUB_DISABLE_TELEMETRY is False

    def test_a_cold_cache_is_refused(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.onnx_runtime import hf_hub_download_local_first

        seen = self._fake_hub(monkeypatch, cached=None)
        with pytest.raises(OfflineEgressBlocked):
            hf_hub_download_local_first("acme/model", "model.onnx")
        # The cache lookup ran; the network download never did.
        assert seen == [True]

    def test_a_warm_cache_still_resolves_offline(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.onnx_runtime import hf_hub_download_local_first

        self._fake_hub(monkeypatch, cached="/cache/acme/model.onnx")
        assert hf_hub_download_local_first("acme/model", "model.onnx") == "/cache/acme/model.onnx"

    def test_allow_network_false_still_raises_the_cache_error(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``allow_network=False`` never reaches the guard, so the caller keeps
        seeing the local-lookup error it already handles."""
        from huggingface_hub.errors import LocalEntryNotFoundError

        from headroom.onnx_runtime import hf_hub_download_local_first

        self._fake_hub(monkeypatch, cached=None)
        with pytest.raises(LocalEntryNotFoundError):
            hf_hub_download_local_first("acme/model", "model.onnx", allow_network=False)


# ───────────── path 4b: tiktoken's vocabulary download on a cache miss ──────

# tiktoken fetches a BPE vocabulary from openaipublic.blob.core.windows.net the
# first time an encoding is built, unless the file is in its cache. Headroom
# builds o200k_base for every Claude token count and cl100k_base for the CCR
# payload gate, so an air-gapped proxy without a pre-seeded cache downloaded
# both on its first request. The fake encoding below goes through the real
# tiktoken registry and the real ``load.read_file_cached``, with a vocabulary
# small enough to seed into a temporary cache.

_TIKTOKEN_HOST = "openaipublic.blob.core.windows.net"
_FAKE_ENCODING = "headroom_offline_test"
_FAKE_VOCAB_URL = f"https://{_TIKTOKEN_HOST}/encodings/{_FAKE_ENCODING}.tiktoken"
# The .tiktoken format: one "<base64 token> <rank>" line per token.
_FAKE_VOCAB = b"YQ== 0\nYg== 1\n"


def _fake_encoding_constructor() -> dict[str, object]:
    import tiktoken.load

    return {
        "name": _FAKE_ENCODING,
        "pat_str": r"\S|\s",
        "mergeable_ranks": tiktoken.load.load_tiktoken_bpe(_FAKE_VOCAB_URL),
        "special_tokens": {},
    }


@pytest.fixture
def tiktoken_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty TIKTOKEN_CACHE_DIR, no encodings built yet in this process, and
    Headroom's own load memo cleared, so every load really reaches the cache."""
    pytest.importorskip("tiktoken")
    import tiktoken.registry

    from headroom.tokenizers import tiktoken_counter

    cache = tmp_path / "tiktoken"
    cache.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    if tiktoken.registry.ENCODING_CONSTRUCTORS is None:
        tiktoken.registry._find_constructors()
    monkeypatch.setitem(
        tiktoken.registry.ENCODING_CONSTRUCTORS, _FAKE_ENCODING, _fake_encoding_constructor
    )
    monkeypatch.setattr(tiktoken_counter, "_slots", {})
    tiktoken_counter._get_encoding.cache_clear()
    yield cache
    tiktoken_counter._get_encoding.cache_clear()


def _seed(cache: Path, url: str, data: bytes) -> None:
    import hashlib

    (cache / hashlib.sha1(url.encode()).hexdigest()).write_bytes(data)


@pytest.fixture
def vocab_downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every vocabulary download tiktoken attempts, and serve the fake
    vocabulary, so a test can tell "refused" from "fetched" without a network."""
    requests = pytest.importorskip("requests")
    fetched: list[str] = []

    def _get(url: str, *args: object, **kwargs: object) -> object:
        fetched.append(url)
        return SimpleNamespace(content=_FAKE_VOCAB, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", _get)
    return fetched


class TestTiktokenVocabOffline:
    def test_a_cold_cache_refuses_instead_of_dialling(
        self, offline: None, no_dns: None, no_sockets: None, tiktoken_cache: Path
    ) -> None:
        from headroom.tokenizers.tiktoken_counter import TiktokenLoadError, load_encoding

        with pytest.raises(TiktokenLoadError) as excinfo:
            load_encoding("o200k_base")
        blocked = excinfo.value.__cause__
        assert isinstance(blocked, OfflineEgressBlocked)
        assert _refused_hostname(blocked) == _TIKTOKEN_HOST
        assert "TIKTOKEN_CACHE_DIR" in str(excinfo.value)

    def test_a_warm_cache_still_loads_offline(
        self, offline: None, no_sockets: None, tiktoken_cache: Path, vocab_downloads: list[str]
    ) -> None:
        from headroom.tokenizers.tiktoken_counter import load_encoding

        _seed(tiktoken_cache, _FAKE_VOCAB_URL, _FAKE_VOCAB)
        assert load_encoding(_FAKE_ENCODING).encode("ab") == [0, 1]
        assert vocab_downloads == []

    def test_a_refusal_is_not_remembered(
        self,
        offline: None,
        no_sockets: None,
        tiktoken_cache: Path,
        vocab_downloads: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pre-seeding the cache after a refusal works without a restart: the
        retry after the short offline cooldown runs in the background and the
        loader adopts it once it lands."""
        import time

        from headroom.tokenizers import tiktoken_counter
        from headroom.tokenizers.tiktoken_counter import (
            TiktokenLoadError,
            TiktokenVocabNotCached,
            load_encoding,
        )

        monkeypatch.setattr(tiktoken_counter, "_OFFLINE_RETRY_SECONDS", 0.0)
        with pytest.raises(TiktokenVocabNotCached):
            load_encoding(_FAKE_ENCODING)
        assert vocab_downloads == []
        _seed(tiktoken_cache, _FAKE_VOCAB_URL, _FAKE_VOCAB)
        deadline = time.monotonic() + 5.0
        while True:
            try:
                enc = load_encoding(_FAKE_ENCODING)
                break
            except TiktokenLoadError:
                assert time.monotonic() < deadline, "the seeded vocab was never picked up"
                time.sleep(0.02)
        assert enc.encode("a") == [0]
        assert vocab_downloads == []

    def test_online_a_cold_cache_still_downloads(
        self, monkeypatch: pytest.MonkeyPatch, tiktoken_cache: Path, vocab_downloads: list[str]
    ) -> None:
        from headroom.tokenizers.tiktoken_counter import load_encoding

        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        assert load_encoding(_FAKE_ENCODING).encode("b") == [1]
        assert vocab_downloads == [_FAKE_VOCAB_URL]

    def test_a_host_applications_own_load_is_not_refused(
        self, offline: None, tiktoken_cache: Path, vocab_downloads: list[str]
    ) -> None:
        """HEADROOM_OFFLINE governs the connections Headroom decides to make.
        The guard sits in tiktoken's module, so it must only fire inside a
        Headroom load, not on the host's own tiktoken use on another thread."""
        import tiktoken

        from headroom.tokenizers.tiktoken_counter import TiktokenVocabNotCached, load_encoding

        with pytest.raises(TiktokenVocabNotCached):
            load_encoding(_FAKE_ENCODING)
        assert tiktoken.get_encoding(_FAKE_ENCODING).encode("a") == [0]
        assert vocab_downloads == [_FAKE_VOCAB_URL]

    def test_a_tiktoken_without_read_file_fails_closed_offline(
        self,
        offline: None,
        no_dns: None,
        no_sockets: None,
        tiktoken_cache: Path,
        vocab_downloads: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If a future tiktoken drops ``load.read_file``, the download can no
        longer be told apart from a cache hit, so offline refuses the load."""
        import tiktoken.load

        from headroom.tokenizers.tiktoken_counter import TiktokenVocabNotCached, load_encoding

        monkeypatch.delattr(tiktoken.load, "read_file")
        _seed(tiktoken_cache, _FAKE_VOCAB_URL, _FAKE_VOCAB)
        with pytest.raises(TiktokenVocabNotCached) as excinfo:
            load_encoding(_FAKE_ENCODING)
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
        assert vocab_downloads == []

    def test_a_tiktoken_without_read_file_still_loads_online(
        self,
        tiktoken_cache: Path,
        vocab_downloads: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import tiktoken.load

        from headroom.tokenizers.tiktoken_counter import load_encoding

        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        monkeypatch.delattr(tiktoken.load, "read_file")
        _seed(tiktoken_cache, _FAKE_VOCAB_URL, _FAKE_VOCAB)
        assert load_encoding(_FAKE_ENCODING).encode("a") == [0]

    def test_a_replaced_read_file_is_guarded_again(
        self,
        offline: None,
        no_sockets: None,
        tiktoken_cache: Path,
        vocab_downloads: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A tiktoken.load.read_file replaced after the guard was installed (a
        module reload, a host's own patch) must not let a download through."""
        import requests
        import tiktoken.load

        from headroom.tokenizers import tiktoken_counter
        from headroom.tokenizers.tiktoken_counter import TiktokenVocabNotCached, load_encoding

        with pytest.raises(TiktokenVocabNotCached):
            load_encoding(_FAKE_ENCODING)
        monkeypatch.setattr(
            tiktoken.load, "read_file", lambda blobpath, *a, **k: requests.get(blobpath).content
        )
        # Forget the first refusal, so the next call runs a fresh load through the
        # replacement instead of replaying the cooldown's refusal.
        tiktoken_counter._get_encoding.cache_clear()
        tiktoken_counter._slots.clear()
        with pytest.raises(TiktokenVocabNotCached):
            load_encoding(_FAKE_ENCODING)
        assert getattr(tiktoken.load.read_file, tiktoken_counter._GUARD_MARKER, False)
        assert vocab_downloads == []

    def test_the_claude_token_counter_falls_back_to_estimation(
        self, offline: None, no_sockets: None, tiktoken_cache: Path, vocab_downloads: list[str]
    ) -> None:
        """The proxy's path: Claude is priced against o200k_base."""
        from headroom.tokenizers.estimator import EstimatingTokenCounter
        from headroom.tokenizers.registry import TokenizerRegistry

        TokenizerRegistry.clear_cache()
        try:
            counter = TokenizerRegistry.get("claude-haiku-4-5")
            assert isinstance(counter, EstimatingTokenCounter)
            assert counter.count_text("hello world") > 0
        finally:
            TokenizerRegistry.clear_cache()
        assert vocab_downloads == []

    def test_the_kompress_payload_counter_does_not_fetch_or_stick(
        self,
        offline: None,
        no_sockets: None,
        tiktoken_cache: Path,
        vocab_downloads: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The CCR payload counter used a bare tiktoken.get_encoding. Offline it
        must count characters without a download, and must not remember the
        refusal, so a vocabulary that becomes available is used afterwards."""
        from headroom.tokenizers import tiktoken_counter
        from headroom.transforms import kompress_compressor as kc

        monkeypatch.setattr(kc, "_payload_encoder", None)
        assert kc.payload_tokens("alpha beta") == len("alpha beta")
        assert vocab_downloads == []
        assert kc._payload_encoder is None

        monkeypatch.setattr(
            tiktoken_counter,
            "load_encoding",
            lambda _name: SimpleNamespace(encode=lambda text, **_kw: text.split()),
        )
        assert kc.payload_tokens("alpha beta") == 2


# ───────────────── path 3: the Rust HuggingFace fetch (parity) ──────────────

_RUST_OFFLINE = REPO_ROOT / "crates" / "headroom-core" / "src" / "offline.rs"
# Every Rust Hub download (tokenizer, embedder) builds its client in hf_cache::hub_api.
_RUST_HF = REPO_ROOT / "crates" / "headroom-core" / "src" / "hf_cache.rs"


class TestRustOfflineParity:
    """The Rust core reads the same switch from the same process environment.

    The runtime assertion ("``from_pretrained`` returns ``Offline`` and never
    reaches the Hub") lives in ``hf_impl.rs``'s own ``#[cfg(test)]`` module,
    because a socket-level assertion has to run inside the process that would
    open the socket. What pytest can usefully add is the part cargo cannot
    see: that the two halves of one switch still agree.
    """

    def test_rust_guard_exists_and_reads_the_same_env_var(self) -> None:
        source = _RUST_OFFLINE.read_text(encoding="utf-8")
        assert 'pub const OFFLINE_ENV: &str = "HEADROOM_OFFLINE";' in source
        assert "pub fn guard_egress(" in source

    def test_truthy_values_match_the_python_side(self) -> None:
        from headroom.offline import _TRUE_VALUES

        source = _RUST_OFFLINE.read_text(encoding="utf-8")
        match = re.search(r"const TRUE_VALUES: \[&str; \d+\] = \[(.*?)\];", source, re.DOTALL)
        assert match, "TRUE_VALUES not found in crates/headroom-core/src/offline.rs"
        rust_values = set(re.findall(r'"([^"]+)"', match.group(1)))
        assert rust_values == set(_TRUE_VALUES), (
            "HEADROOM_OFFLINE truthiness has drifted between Python and Rust. "
            f"python={sorted(_TRUE_VALUES)} rust={sorted(rust_values)}. A "
            "deployment that reads as offline to one runtime and online to the "
            "other is exactly the hole this switch is supposed to close."
        )

    def test_trim_chars_match_the_python_side(self) -> None:
        """Value parity is only half of it.

        The old pair diffed the accepted token sets and nothing else, so it was
        green while Python used ``str.strip()`` (which strips U+001C-U+001F)
        and Rust used ``str::trim()`` (which does not). Normalisation is part
        of the contract; this pins the set both sides trim.
        """
        from headroom.offline import _TRIM_CHARS

        source = _RUST_OFFLINE.read_text(encoding="utf-8")
        match = re.search(r"const TRIM_CHARS: \[char; \d+\] = \[(.*?)\];", source, re.DOTALL)
        assert match, "TRIM_CHARS not found in crates/headroom-core/src/offline.rs"
        rust_chars = set()
        # One Rust char literal is exactly one character: an escape, or a
        # single non-quote. The `(...)+` this replaces could backtrack
        # exponentially on a long unterminated run (CodeQL py/redos) and was
        # matching something the grammar does not even allow.
        for literal in re.findall(r"'(\\u\{[0-9a-fA-F]{1,6}\}|\\.|[^'\\])'", match.group(1)):
            escape = re.fullmatch(r"\\u\{([0-9a-fA-F]+)\}", literal)
            if escape:
                rust_chars.add(chr(int(escape.group(1), 16)))
            else:
                rust_chars.add({"\\t": "\t", "\\n": "\n", "\\r": "\r"}.get(literal, literal))
        assert rust_chars == set(_TRIM_CHARS), (
            "HEADROOM_OFFLINE trimming has drifted between Python and Rust. "
            f"python={sorted(map(ord, _TRIM_CHARS))} rust={sorted(map(ord, rust_chars))}. "
            "A value that normalises differently in the two runtimes air-gaps "
            "one half of the process and not the other."
        )

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("1", True),
            (" 1 ", True),
            ("\t1\n", True),
            ("\r\n TRUE \r\n", True),
            ("\x0byes\x0c", True),
            # U+001C-U+001F: whitespace to str.strip(), not to str::trim().
            # This pair is the regression the token-set diff could not see.
            ("\x1c1", False),
            ("1\x1f", False),
            # Unicode spaces: whitespace to str::trim(), and (NBSP) to
            # str.strip() as well. Neither trims them now.
            ("\xa01", False),
            ("\u2007on", False),
            ("", False),
            (" ", False),
        ],
    )
    def test_normalisation_matches_the_rust_side(
        self, monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool
    ) -> None:
        """Same table as ``offline::tests::normalisation_matches_python``.

        Duplicated rather than shared because the point is that two separate
        implementations agree; a shared fixture would only prove one of them
        reads the fixture.
        """
        from headroom.offline import is_offline

        monkeypatch.setenv("HEADROOM_OFFLINE", raw)
        assert is_offline() is expected

    def test_the_rust_normalisation_table_covers_the_same_cases(self) -> None:
        """If one side's table grows a case the other lacks, the pair stops
        being a parity test and becomes two independent tests that happen to
        share a name."""
        source = _RUST_OFFLINE.read_text(encoding="utf-8")
        assert "fn normalisation_matches_python()" in source
        for needle in ('"\\u{1c}1"', '"1\\u{1f}"', '"\\u{a0}1"', '"\\u{2007}on"'):
            assert needle in source, f"rust normalisation table is missing {needle}"

    def test_hf_fetch_guards_before_it_builds_a_client(self) -> None:
        source = _RUST_HF.read_text(encoding="utf-8")
        # Within hub_api itself: a guard elsewhere in the file does not count.
        fn_at = source.index("pub(crate) fn hub_api(")
        body = source[fn_at : source.index("\n}\n", fn_at)]
        assert "guard_egress(" in body, "hf_cache::hub_api does not consult the offline guard"
        guard_at = body.index("guard_egress(")
        api_at = body.index("hf_hub::api::sync::ApiBuilder::from_cache(")
        assert guard_at < api_at, (
            "the offline guard runs after ApiBuilder::build(), which already resolves the "
            "Hub endpoint and builds the ureq agent — guard before the client "
            "exists, not before the request"
        )


# ─────────── the refusal has to survive the fail-open handlers ──────────────


class TestRefusalSurvivesFailOpenHandlers:
    """Raising was never the hard part; being heard was.

    Under ``HEADROOM_OFFLINE=1`` + ``HEADROOM_KOMPRESS_ENDPOINT``, a full
    ``/v1/messages`` request used to return **200 with the content
    uncompressed** while ``guard_egress`` had fired twice: every fail-open
    ``except Exception`` between the guard and the response logged a warning
    and passed the content through. Each site below is one of those handlers,
    exercised with a compressor that refuses.
    """

    def test_thinking_compactor_does_not_swallow_it(self) -> None:
        """``_memo_compact`` wraps ``kompress.compress(...)`` — the very call
        the in-``compress()`` guard protects — in ``except Exception``."""
        from headroom.transforms.thinking_compactor import _memo_compact

        class _Refusing:
            def compress(self, text: str, allow_download: bool = False) -> object:
                raise OfflineEgressBlocked("remote Kompress inference", "https://k.example.com")

        with pytest.raises(OfflineEgressBlocked):
            _memo_compact("a2 offline probe, unique so the memo cache misses", _Refusing())

    def test_kompress_model_ready_does_not_report_a_refusal_as_ready(self) -> None:
        """``_kompress_model_ready`` answered ``except Exception: return True``
        — reporting a policy refusal as "the model is ready"."""
        from headroom.transforms.content_router import ContentRouter

        class _Stub:
            config = SimpleNamespace(enable_kompress=True)
            _runtime_kompress_model = None
            _kompress_model_ready = ContentRouter._kompress_model_ready

            def _get_kompress(self) -> object:
                raise OfflineEgressBlocked("remote Kompress inference", "https://k.example.com")

        with pytest.raises(OfflineEgressBlocked):
            _Stub()._kompress_model_ready()

    def test_the_router_reaching_for_remote_kompress_propagates(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.transforms.content_router import ContentRouter

        monkeypatch.setenv("HEADROOM_KOMPRESS_ENDPOINT", "https://kompress.example.com")

        class _Stub:
            config = SimpleNamespace(ccr_inject_marker=True)
            _kompress_remote = None
            _get_remote_kompress = ContentRouter._get_remote_kompress

        with pytest.raises(OfflineEgressBlocked):
            _Stub()._get_remote_kompress()

    def test_the_native_detector_fallback_reraises_it(self) -> None:
        """``_detect_content``'s ``except BaseException`` degrades a native
        panic to the pure-Python detector. It re-raises the control-flow
        BaseExceptions; the air-gap refusal is now on that list."""
        from headroom.transforms import content_router

        source = Path(content_router.__file__).read_text(encoding="utf-8")
        assert (
            "except (KeyboardInterrupt, SystemExit, GeneratorExit, OfflineEgressBlocked):" in source
        )


class TestBackgroundDownloadThreads:
    """The two daemon threads that fetch the Kompress model are the one place
    where propagating is the wrong answer.

    They are background *refreshes*, not the request path, and an unhandled
    ``BaseException`` in a thread reaches ``threading.excepthook`` as a bare
    traceback — on every air-gapped startup with a cold cache. Both handle the
    refusal explicitly and report it with the switch named, which is what
    ``is_offline()``'s "skip an optional refresh" case is for.
    """

    def test_prefetch_reports_the_refusal_and_stops(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        import huggingface_hub
        from huggingface_hub.errors import LocalEntryNotFoundError

        from headroom.transforms import kompress_compressor

        attempts: list[str] = []

        def fake_download(repo_id, filename, *, revision=None, local_files_only=False):
            attempts.append(filename)
            raise LocalEntryNotFoundError("cold cache")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        monkeypatch.setattr(kompress_compressor, "_kompress_cache", {})

        with caplog.at_level("WARNING"):
            assert kompress_compressor.prefetch_kompress_artifacts("acme/model") is False
        assert "HEADROOM_OFFLINE" in caplog.text
        # One candidate tried, then it stops: every other candidate would be
        # refused for the same reason.
        assert len(attempts) == 1

    def test_background_download_reports_the_refusal(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        from headroom.transforms import kompress_compressor

        def refuse(*args: object, **kwargs: object) -> None:
            raise OfflineEgressBlocked("HuggingFace download of acme/model", "huggingface.co")

        monkeypatch.setattr(kompress_compressor, "_load_kompress", refuse)
        with caplog.at_level("WARNING"):
            kompress_compressor._background_download("acme/model", "cpu")
        assert "refused" in caplog.text
        assert "HEADROOM_OFFLINE" in caplog.text


class TestModelLoadersDegradeExplicitly:
    """Where a refusal SHOULD become a degradation, it is written down.

    ``OfflineEgressBlocked`` escaping ``except Exception`` is the point — but
    fetching public model weights is not data leaving the box, and failing a
    user's request because an optional compressor could not reach the Hub would
    punish the request for a decision the operator made about the host. Each
    optional model loader therefore translates the refusal into its own
    "model unavailable" error, explicitly, naming the switch in the log. That
    keeps the pre-existing degradation for an air-gapped box with a cold cache,
    and keeps the translation reviewable instead of inherited.
    """

    @staticmethod
    def _cold_hub(monkeypatch: pytest.MonkeyPatch) -> None:
        import huggingface_hub
        from huggingface_hub.errors import LocalEntryNotFoundError

        def fake_download(repo_id, filename, *, revision=None, local_files_only=False):
            raise LocalEntryNotFoundError("cold cache")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    def test_kompress_reports_not_cached_rather_than_a_bare_refusal(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.transforms.kompress_compressor import (
            KompressModelNotCached,
            _hf_artifact,
        )

        self._cold_hub(monkeypatch)
        with pytest.raises(KompressModelNotCached) as excinfo:
            _hf_artifact("acme/model", "model.onnx", allow_network=True)
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)

    def test_the_image_router_degrades_the_same_way_it_always_did(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.image.onnx_router import _hf_artifact

        self._cold_hub(monkeypatch)
        with pytest.raises(RuntimeError) as excinfo:
            _hf_artifact("acme/router", "model_quantized.onnx")
        assert not isinstance(excinfo.value, OfflineEgressBlocked)
        assert "HEADROOM_OFFLINE" in str(excinfo.value)
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)

    def test_the_onnx_candidate_loop_refuses_once_then_checks_the_cache(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        """The loader tries several ONNX filenames in turn. A refusal for the
        first says nothing about the rest, so they are still looked up — but
        cache-only, so the refusal is logged once and never retried."""
        import huggingface_hub
        from huggingface_hub.errors import LocalEntryNotFoundError

        from headroom.transforms import kompress_compressor

        attempts: list[tuple[str, bool]] = []

        def fake_download(repo_id, filename, *, revision=None, local_files_only=False):
            attempts.append((filename, local_files_only))
            raise LocalEntryNotFoundError("cold cache")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        with (
            caplog.at_level("WARNING"),
            pytest.raises(kompress_compressor.KompressModelNotCached) as excinfo,
        ):
            kompress_compressor._create_onnx_session("acme/model", [], allow_download=True)
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
        assert [f for f, _ in attempts] == list(kompress_compressor._onnx_filename_candidates())
        assert all(local for _, local in attempts), "nothing may reach the network path"
        assert caplog.text.count("HEADROOM_OFFLINE forbids fetching it") == 1

    def test_a_cached_fallback_candidate_still_loads_offline(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Devin: the first candidate uncached must not hide a cached second one."""
        import sys

        import huggingface_hub

        from headroom.transforms import kompress_compressor

        first, second = kompress_compressor._onnx_filename_candidates()[:2]

        def fake_download(repo_id, filename, *, revision=None, local_files_only=False):
            if filename == second:
                return f"/cache/{filename}"
            # A plain OSError rather than LocalEntryNotFoundError: conftest
            # turns the latter into a skip, which would hide a regression here.
            raise OSError("cold cache")

        loaded: list[str] = []

        def fake_session(path, *args, **kwargs):
            loaded.append(path)
            return SimpleNamespace(path=path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
        monkeypatch.setitem(
            sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=fake_session)
        )
        monkeypatch.setattr(kompress_compressor, "_onnx_session_options", lambda ort: None)
        monkeypatch.setattr(kompress_compressor, "_smoke_run", lambda session: None)

        session = kompress_compressor._create_onnx_session("acme/model", [], allow_download=True)
        assert session.path == f"/cache/{second}"
        assert loaded == [f"/cache/{second}"]

    def test_an_uncached_tokenizer_is_refused_not_fetched(
        self, offline: None, no_sockets: None
    ) -> None:
        """Devin: cached weights plus an uncached ModernBERT tokenizer fell
        through to ``from_pretrained(local_files_only=False)`` unguarded."""
        from headroom.transforms import kompress_compressor

        calls: list[bool] = []

        class _AutoTokenizer:
            @staticmethod
            def from_pretrained(name: str, *, local_files_only: bool, **_kwargs: object) -> object:
                calls.append(local_files_only)
                if local_files_only:
                    raise OSError("not cached")
                raise SocketOpened(f"would fetch {name} from the Hub")

        with pytest.raises(kompress_compressor.KompressModelNotCached) as excinfo:
            kompress_compressor._load_modernbert_tokenizer(_AutoTokenizer, allow_download=True)
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
        assert calls == [True]

    @pytest.mark.parametrize(
        ("loader", "missing", "flag"),
        [
            ("_load_classifier", "tokenizer.json", "_classifier_session"),
            ("_load_siglip", "text_embeddings.npz", "_siglip_session"),
        ],
    )
    def test_the_image_router_is_not_left_half_loaded(
        self,
        offline: None,
        no_sockets: None,
        monkeypatch: pytest.MonkeyPatch,
        loader: str,
        missing: str,
        flag: str,
    ) -> None:
        """Devin: the session doubles as the "loaded" flag, so publishing it
        before a later artifact is refused left a router that never retried."""
        import sys

        from headroom.image import onnx_router

        def fake_artifact(repo: str, filename: str) -> str:
            if filename == missing:
                raise RuntimeError("not cached and HEADROOM_OFFLINE forbids fetching it")
            return f"/cache/{filename}"

        monkeypatch.setattr(onnx_router, "_hf_artifact", fake_artifact)
        monkeypatch.setitem(
            sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda *a, **k: object())
        )
        monkeypatch.setattr(onnx_router, "create_cpu_session_options", lambda *a, **k: None)
        router = onnx_router.OnnxTechniqueRouter()
        with pytest.raises(RuntimeError):
            getattr(router, loader)()
        assert getattr(router, flag) is None

    def test_a_warm_cache_is_unaffected(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The translation must not fire when nothing was refused."""
        import huggingface_hub

        from headroom.transforms.kompress_compressor import _hf_artifact

        monkeypatch.setattr(
            huggingface_hub,
            "hf_hub_download",
            lambda *a, **k: "/cache/acme/model.onnx",
        )
        assert _hf_artifact("acme/model", "model.onnx", allow_network=True) == (
            "/cache/acme/model.onnx"
        )


# ───────── Transformers / sentence-transformers / datasets loaders ─────────
#
# Jerrett's review of the chokepoint PR: with HEADROOM_OFFLINE=1 and an
# explicit HF_HUB_OFFLINE=0, ``apply_offline_env`` keeps the operator's value
# (it uses setdefault), huggingface_hub's offline constant stays false even
# with TRANSFORMERS_OFFLINE=1, and the public ``MLModelRegistry.get_siglip()``
# reached two ``from_pretrained`` calls with no ``local_files_only`` and no
# guard. The technique-router loaders and the Kompress PyTorch encoder had the
# same shape. Every test below runs under exactly that configuration, with
# fake loaders and the socket AND DNS entry points booby-trapped, and asserts
# that the only load attempted is the cache-only one.


@pytest.fixture
def offline_with_hf_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """HEADROOM_OFFLINE=1 with the operator explicitly re-enabling the Hub."""
    from headroom.offline import apply_offline_env

    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    apply_offline_env()
    # The premise of the review: the explicit override survives, so the
    # HuggingFace env flags are NOT what keeps these loaders off the network.
    assert os.environ["HF_HUB_OFFLINE"] == "0"


@pytest.fixture
def no_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed on name resolution too: a loader that resolves
    huggingface.co has already decided to dial out, even if the connect is
    later refused by something else."""

    def _getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        raise SocketOpened(f"DNS lookup of {host!r} attempted")

    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)


class _FakeHfLoader:
    """A ``from_pretrained``-shaped callable recording every attempt.

    ``cached`` decides the cache-only answer. A non-cache-only attempt is the
    download, so it raises :class:`SocketOpened` — the test fails at the exact
    point a real loader would have reached the Hub.
    """

    def __init__(self, *, cached: bool) -> None:
        self.cached = cached
        self.calls: list[tuple[str, bool]] = []

    def __call__(self, name: str, *, local_files_only: bool = False, **_kwargs: object) -> object:
        self.calls.append((name, local_files_only))
        if local_files_only:
            if self.cached:
                return SimpleNamespace(name=name, eval=lambda: None, to=lambda device: None)
            raise OSError(f"{name} is not in the local cache")
        raise SocketOpened(f"would download {name} from the Hub")

    @property
    def from_pretrained(self) -> _FakeHfLoader:
        return self


@pytest.fixture
def fake_transformers(monkeypatch: pytest.MonkeyPatch) -> dict[str, _FakeHfLoader]:
    """Replace ``transformers`` with cold-cache fake Auto* classes."""
    import sys

    loaders = {
        name: _FakeHfLoader(cached=False)
        for name in (
            "AutoModel",
            "AutoProcessor",
            "AutoTokenizer",
            "AutoModelForSequenceClassification",
        )
    }
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(**loaders))
    return loaders


class TestHfLoaderHelper:
    """``onnx_runtime.hf_from_pretrained_local_first`` is the one place the
    order lives: cache-only first, guard_egress on a miss, remote last."""

    def test_a_cold_cache_is_refused_before_any_remote_attempt(
        self, offline_with_hf_override: None, no_sockets: None, no_dns: None
    ) -> None:
        from headroom.onnx_runtime import hf_from_pretrained_local_first

        loader = _FakeHfLoader(cached=False)
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            hf_from_pretrained_local_first(loader, "acme/model", purpose="test model")
        assert loader.calls == [("acme/model", True)]
        assert _refused_hostname(excinfo.value) == "huggingface.co"

    def test_a_warm_cache_loads_offline_without_the_network(
        self, offline_with_hf_override: None, no_sockets: None, no_dns: None
    ) -> None:
        from headroom.onnx_runtime import hf_from_pretrained_local_first

        loader = _FakeHfLoader(cached=True)
        model = hf_from_pretrained_local_first(loader, "acme/model", purpose="test model")
        assert model.name == "acme/model"
        assert loader.calls == [("acme/model", True)]

    def test_online_a_cold_cache_still_downloads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from headroom.onnx_runtime import hf_from_pretrained_local_first

        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        loader = _FakeHfLoader(cached=False)
        with pytest.raises(SocketOpened):
            hf_from_pretrained_local_first(loader, "acme/model", purpose="test model")
        assert loader.calls == [("acme/model", True), ("acme/model", False)]

    def test_cache_only_mode_re_raises_the_miss(
        self, offline_with_hf_override: None, no_sockets: None, no_dns: None
    ) -> None:
        from headroom.onnx_runtime import hf_from_pretrained_local_first

        loader = _FakeHfLoader(cached=False)
        with pytest.raises(OSError, match="not in the local cache"):
            hf_from_pretrained_local_first(
                loader, "acme/model", purpose="test model", allow_network=False
            )
        assert loader.calls == [("acme/model", True)]

    def test_a_broken_local_directory_is_not_turned_into_a_download(
        self, offline_with_hf_override: None, no_sockets: None, no_dns: None, tmp_path: Path
    ) -> None:
        from headroom.onnx_runtime import hf_from_pretrained_local_first

        loader = _FakeHfLoader(cached=False)
        with pytest.raises(OSError, match="not in the local cache"):
            hf_from_pretrained_local_first(loader, str(tmp_path), purpose="test model")
        assert loader.calls == [(str(tmp_path), True)]


class TestRegistryLoadersWithExplicitHfOverride:
    """``MLModelRegistry`` is public API; its loaders are what the review
    reproduced against."""

    def test_get_siglip_refuses_legibly(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_transformers: dict[str, _FakeHfLoader],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from headroom.models.ml_models import MLModelRegistry, ModelUnavailableOffline

        name = "acme/siglip-cold"
        with caplog.at_level("WARNING"), pytest.raises(ModelUnavailableOffline) as excinfo:
            MLModelRegistry.get_siglip(model_name=name, device="cpu")
        assert isinstance(excinfo.value, RuntimeError), "callers degrade on RuntimeError"
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
        assert "HEADROOM_OFFLINE" in str(excinfo.value)
        assert "HEADROOM_OFFLINE" in caplog.text
        assert fake_transformers["AutoModel"].calls == [(name, True)]
        assert fake_transformers["AutoProcessor"].calls == []
        assert f"siglip:{name}" not in MLModelRegistry.loaded_models()

    def test_get_siglip_loads_from_a_warm_cache(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_transformers: dict[str, _FakeHfLoader],
    ) -> None:
        from headroom.models.ml_models import MLModelRegistry

        name = "acme/siglip-warm"
        fake_transformers["AutoModel"].cached = True
        fake_transformers["AutoProcessor"].cached = True
        try:
            model, processor = MLModelRegistry.get_siglip(model_name=name, device="cpu")
            assert (model.name, processor.name) == (name, name)
            assert fake_transformers["AutoModel"].calls == [(name, True)]
            assert fake_transformers["AutoProcessor"].calls == [(name, True)]
        finally:
            MLModelRegistry.unload_many([f"siglip:{name}"])

    def test_get_technique_router_refuses_legibly(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_transformers: dict[str, _FakeHfLoader],
    ) -> None:
        from headroom.models.ml_models import MLModelRegistry, ModelUnavailableOffline

        name = "acme/technique-router-cold"
        with pytest.raises(ModelUnavailableOffline) as excinfo:
            MLModelRegistry.get_technique_router(model_path=name, device="cpu")
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
        assert fake_transformers["AutoTokenizer"].calls == [(name, True)]
        assert fake_transformers["AutoModelForSequenceClassification"].calls == []

    def test_get_technique_router_model_half_is_guarded_too(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_transformers: dict[str, _FakeHfLoader],
    ) -> None:
        """Tokenizer cached, classifier weights not: the second loader must be
        refused on its own, not ride on the first one having succeeded."""
        from headroom.models.ml_models import MLModelRegistry, ModelUnavailableOffline

        name = "acme/technique-router-half"
        fake_transformers["AutoTokenizer"].cached = True
        with pytest.raises(ModelUnavailableOffline):
            MLModelRegistry.get_technique_router(model_path=name, device="cpu")
        assert fake_transformers["AutoModelForSequenceClassification"].calls == [(name, True)]

    def test_get_sentence_transformer_refuses_legibly(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import sys

        from headroom.models.ml_models import MLModelRegistry, ModelUnavailableOffline

        loader = _FakeHfLoader(cached=False)
        monkeypatch.setitem(
            sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=loader)
        )
        name = "acme/minilm-cold"
        with pytest.raises(ModelUnavailableOffline):
            MLModelRegistry.get_sentence_transformer(name, device="cpu")
        assert loader.calls == [(name, True)]

    def test_the_pytorch_image_router_is_refused_not_fetched(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_transformers: dict[str, _FakeHfLoader],
    ) -> None:
        """The degradation end to end through ``TrainedRouter``: the SigLIP
        load is refused as ``ModelUnavailableOffline`` — a RuntimeError, which
        ``ImageCompressor``'s existing ``except Exception`` turns into
        "preserve the image" — and nothing is downloaded."""
        pytest.importorskip("torch")
        from headroom.image.trained_router import TrainedRouter
        from headroom.models.ml_models import ModelUnavailableOffline

        fake_transformers["AutoTokenizer"].cached = True
        fake_transformers["AutoModelForSequenceClassification"].cached = True
        router = TrainedRouter(model_path="acme/router-warm", use_siglip=True, device="cpu")
        try:
            with pytest.raises(ModelUnavailableOffline):
                router._load_models()
            assert fake_transformers["AutoModel"].calls, "SigLIP was never attempted"
            assert all(local for _, local in fake_transformers["AutoModel"].calls)
        finally:
            router.release_models()


class TestKompressEncoderWithExplicitHfOverride:
    def test_the_pytorch_encoder_is_refused_not_fetched(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_transformers: dict[str, _FakeHfLoader],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """``allow_download=True`` used to become ``local_files_only=False``
        straight away: no cache attempt, no guard."""
        pytest.importorskip("torch")
        from headroom.transforms import kompress_compressor

        model_cls = kompress_compressor._get_model_class()
        with (
            caplog.at_level("WARNING"),
            pytest.raises(kompress_compressor.KompressModelNotCached) as excinfo,
        ):
            model_cls(allow_download=True)
        assert isinstance(excinfo.value.__cause__, OfflineEgressBlocked)
        assert fake_transformers["AutoModel"].calls == [("answerdotai/ModernBERT-base", True)]
        assert "HEADROOM_OFFLINE forbids fetching it" in caplog.text

    def test_the_pytorch_backend_load_degrades_to_not_cached(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        monkeypatch: pytest.MonkeyPatch,
        fake_transformers: dict[str, _FakeHfLoader],
    ) -> None:
        """Through the real backend entry point: KompressModelNotCached is the
        error every caller already maps to the non-ML path."""
        pytest.importorskip("torch")
        from headroom.transforms import kompress_compressor

        monkeypatch.setattr(kompress_compressor, "_kompress_cache", {})
        with pytest.raises(kompress_compressor.KompressModelNotCached):
            kompress_compressor._load_kompress_pytorch(
                "acme/kompress-cold", "cpu", allow_download=True
            )
        assert fake_transformers["AutoModel"].calls
        assert all(local for _, local in fake_transformers["AutoModel"].calls)

    def test_the_tokenizer_under_the_override(
        self, offline_with_hf_override: None, no_sockets: None, no_dns: None
    ) -> None:
        from headroom.transforms import kompress_compressor

        loader = _FakeHfLoader(cached=False)
        with pytest.raises(kompress_compressor.KompressModelNotCached):
            kompress_compressor._load_modernbert_tokenizer(loader, allow_download=True)
        assert loader.calls == [("answerdotai/ModernBERT-base", True)]


class TestEvalDatasetsWithExplicitHfOverride:
    @pytest.fixture
    def fake_datasets(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        import sys

        from huggingface_hub import constants as hf_constants

        config = SimpleNamespace(HF_HUB_OFFLINE=False)
        state = SimpleNamespace(cached=False, calls=[], config=config)

        def load_dataset(path: str, *args: object, **kwargs: object) -> object:
            forced = (config.HF_HUB_OFFLINE, hf_constants.HF_HUB_OFFLINE)
            state.calls.append((path, forced))
            if forced == (True, True):
                if state.cached:
                    return [{"path": path}]
                raise FileNotFoundError(f"{path} is not in the local cache")
            raise SocketOpened(f"would download dataset {path}")

        monkeypatch.setitem(
            sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset, config=config)
        )
        monkeypatch.setitem(sys.modules, "datasets.config", config)
        return state

    def test_a_cold_dataset_is_refused(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_datasets: SimpleNamespace,
    ) -> None:
        from huggingface_hub import constants as hf_constants

        from headroom.evals.datasets import load_hf_dataset

        before = hf_constants.HF_HUB_OFFLINE
        with pytest.raises(OfflineEgressBlocked):
            load_hf_dataset("acme/qa", split="test")
        assert fake_datasets.calls == [("acme/qa", (True, True))]
        assert (fake_datasets.config.HF_HUB_OFFLINE, hf_constants.HF_HUB_OFFLINE) == (
            False,
            before,
        ), "the forced-offline constants must be restored"

    def test_a_cached_dataset_still_loads(
        self,
        offline_with_hf_override: None,
        no_sockets: None,
        no_dns: None,
        fake_datasets: SimpleNamespace,
    ) -> None:
        from headroom.evals.datasets import load_hf_dataset

        fake_datasets.cached = True
        assert load_hf_dataset("acme/qa") == [{"path": "acme/qa"}]
        assert fake_datasets.calls == [("acme/qa", (True, True))]


class TestBroadHandlerSweep:
    """``except Exception`` can no longer swallow the refusal — the type sees
    to that. ``except BaseException`` and bare ``except:`` still can, so they
    are enumerated here and each one has to either re-raise or carry a reason.

    This is the test the brief asked for: "fails if a new broad handler
    swallows it". It is deliberately a whole-tree sweep rather than a list of
    the four handlers that were found, because the four were found by hand and
    the fifth will not be.
    """

    # file -> (line count, reason). Each of these hands the caught exception
    # back to another thread that re-raises it, so the refusal is delayed but
    # never lost.
    _ALLOWED: dict[str, tuple[int, str]] = {
        "tokenizers/huggingface.py": (
            1,
            "relayed: the handler appends to `error` and the calling thread "
            "re-raises it after join(). Not a swallow, a hand-off.",
        ),
        "tokenizers/tiktoken_counter.py": (
            1,
            "relayed: stores into box['err'], re-raised in the calling thread.",
        ),
        "transforms/content_router.py": (
            2,
            "relayed: both are watchdog-thread bodies that store into a box "
            "the caller re-raises from. The third handler in this file, the "
            "native-detect degrade path, re-raises OfflineEgressBlocked "
            "explicitly and so does not appear here.",
        ),
    }

    @staticmethod
    def _broad_handlers() -> dict[str, list[tuple[int, str]]]:
        found: dict[str, list[tuple[int, str]]] = {}
        for path in sorted(PACKAGE_ROOT.rglob("*.py")):
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source)
            except (UnicodeDecodeError, SyntaxError):  # pragma: no cover - defensive
                continue
            lines = source.splitlines()
            hits: list[tuple[int, str]] = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Try):
                    continue
                # A sibling handler that catches the refusal first makes every
                # later handler on this try safe.
                sibling_reraises = any(
                    handler.type is not None
                    and "OfflineEgressBlocked" in ast.unparse(handler.type)
                    and any(isinstance(stmt, ast.Raise) for stmt in handler.body)
                    for handler in node.handlers
                )
                for handler in node.handlers:
                    caught = "" if handler.type is None else ast.unparse(handler.type)
                    if handler.type is not None and "BaseException" not in caught:
                        continue
                    if sibling_reraises:
                        continue
                    if isinstance(handler.body[-1], ast.Raise):
                        continue  # unconditional re-raise
                    if "OfflineEgressBlocked" in ast.unparse(handler):
                        continue  # handled explicitly inside
                    hits.append((handler.lineno, lines[handler.lineno - 1].strip()))
            if hits:
                found[path.relative_to(PACKAGE_ROOT).as_posix()] = sorted(hits)
        return found

    def test_no_broad_handler_swallows_the_refusal(self) -> None:
        problems: list[str] = []
        found = self._broad_handlers()
        for relpath, hits in found.items():
            entry = self._ALLOWED.get(relpath)
            if entry is None:
                shown = "\n".join(f"        line {n}: {text}" for n, text in hits)
                problems.append(f"  headroom/{relpath}\n{shown}")
            elif len(hits) != entry[0]:
                shown = "\n".join(f"        line {n}: {text}" for n, text in hits)
                problems.append(
                    f"  headroom/{relpath} — allowed {entry[0]} handler(s), found {len(hits)}"
                    f"\n{shown}"
                )
        assert not problems, (
            "A broad `except BaseException:` / bare `except:` can swallow "
            "OfflineEgressBlocked.\n\n"
            + "\n".join(problems)
            + "\n\nOfflineEgressBlocked derives from BaseException so that no "
            "`except Exception:` can degrade an air-gap refusal into 'that "
            "feature stopped working'. A handler that catches BaseException "
            "undoes that. Either:\n"
            "  1. re-raise unconditionally (`raise` as the last statement), or\n"
            "  2. add `except OfflineEgressBlocked: raise` ahead of it, or\n"
            "  3. record it in _ALLOWED here with a written reason."
        )

    def test_allowed_reasons_are_written_out(self) -> None:
        for relpath, (count, reason) in self._ALLOWED.items():
            assert count > 0, relpath
            assert len(reason) >= 40, f"{relpath}: reason is too thin to review"

    def test_allowed_has_no_stale_entries(self) -> None:
        found = self._broad_handlers()
        stale = sorted(set(self._ALLOWED) - set(found))
        assert not stale, f"entries with no broad handler left; delete them: {stale}"


# ───────────────── startup refuses a contradictory configuration ────────────


class TestStartupRefusal:
    """An air-gap contradiction is a configuration error, so it is settled at
    startup with the same shape ``_check_rust_core`` uses: say what, say how to
    fix it, exit 78 (``EX_CONFIG``).

    Before this, ``configure_otel_metrics`` was called OUTSIDE the lifespan's
    ``try``, above the line that sets ``app.state.startup_error`` — so the
    refusal escaped as an unhandled error out of ``lifespan`` and took down a
    proxy that had been serving traffic, with a traceback instead of an
    explanation. Only operators who set ``HEADROOM_OTEL_METRICS_ENABLED=1``
    (default off) ever saw it, which is exactly the population that should not
    have to read a stack trace to learn they set two contradictory flags.
    """

    def test_remote_kompress_contradiction_exits_78(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        from headroom.proxy import server

        monkeypatch.setenv("HEADROOM_KOMPRESS_ENDPOINT", "https://kompress.example.com")
        with pytest.raises(SystemExit) as excinfo:
            server._preflight_offline_egress()
        assert excinfo.value.code == 78
        message = capsys.readouterr().err
        assert "HEADROOM_KOMPRESS_ENDPOINT" in message
        # Exact host, parsed out of the message, for the same reason as in
        # TestGuardEgress: a substring check would also pass for a URL that
        # merely contains the host somewhere.
        assert _hostnames_in(message) == {"kompress.example.com"}

    def test_otlp_metrics_contradiction_exits_78(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        from headroom.proxy import server

        monkeypatch.delenv("HEADROOM_KOMPRESS_ENDPOINT", raising=False)
        monkeypatch.setenv("HEADROOM_OTEL_METRICS_ENABLED", "1")
        with pytest.raises(SystemExit) as excinfo:
            server._configure_observability_or_refuse()
        assert excinfo.value.code == 78
        message = capsys.readouterr().err
        # The operator has to leave with a next action, not just a refusal.
        assert "HEADROOM_OTEL_METRICS_EXPORTER=console" in message

    def test_langfuse_contradiction_exits_78(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch, capsys
    ) -> None:
        from headroom.proxy import server

        monkeypatch.delenv("HEADROOM_KOMPRESS_ENDPOINT", raising=False)
        monkeypatch.delenv("HEADROOM_OTEL_METRICS_ENABLED", raising=False)
        monkeypatch.setenv("HEADROOM_LANGFUSE_ENABLED", "1")
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
        with pytest.raises(SystemExit) as excinfo:
            server._configure_observability_or_refuse()
        assert excinfo.value.code == 78
        assert "HEADROOM_LANGFUSE_ENABLED" in capsys.readouterr().err

    def test_an_air_gapped_proxy_with_no_egress_configured_starts(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The common case must stay a no-op — this is a refusal, not a new
        reason for an air-gapped proxy to fail to boot."""
        from headroom.proxy import server

        for name in (
            "HEADROOM_KOMPRESS_ENDPOINT",
            "HEADROOM_OTEL_METRICS_ENABLED",
            "HEADROOM_LANGFUSE_ENABLED",
        ):
            monkeypatch.delenv(name, raising=False)
        assert server._configure_observability_or_refuse() is None

    def test_the_lifespan_routes_through_the_refusing_wrapper(self) -> None:
        """The defect was one of placement, not of logic: the exporter call sat
        outside the lifespan's own try. Pin that it now goes through the
        wrapper, so a future edit cannot quietly move it back."""
        from headroom.proxy import server

        source = Path(server.__file__).read_text(encoding="utf-8")
        assert "_configure_observability_or_refuse()" in source
        lifespan_at = source.index("async def lifespan(")
        body = source[lifespan_at:]
        assert "configure_otel_metrics(" not in body, (
            "lifespan calls configure_otel_metrics directly again; the "
            "OfflineEgressBlocked it can raise is a BaseException and will "
            "escape uvicorn as an unhandled error"
        )


# ───── the nine paths the first cut of this PR blessed instead of guarding ───
#
# Each of these was in `_EGRESS_ALLOWLIST` under an `unguarded` reason that
# said, in effect, "yes, this dials the internet with the air-gap switch on,
# and that is out of scope". They are the paths an operator most obviously
# means to stop: an OAuth exchange with github.com, three pollers on a timer,
# two release downloads, a dataset fetch, and two integrations that put the
# caller's prompt content on the wire to a Headroom-operated host.
#
# Every test here traps the socket rather than only asserting "raises", for the
# reason given on the `no_sockets` fixture: a guard placed after the client is
# constructed passes a raises-check and still leaks a connection.


class TestCopilotAuthOffline:
    """GitHub Copilot device-flow auth and token exchange.

    Four call sites, all funnelling through one `_urlopen` helper. Both layers
    guard: the helper so a fifth call site added later cannot escape, and each
    entry point so the refusal can name the step the operator was trying to
    perform instead of just "authentication".
    """

    def test_device_flow_start_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        from headroom import copilot_auth

        with pytest.raises(OfflineEgressBlocked) as excinfo:
            copilot_auth.start_copilot_device_authorization()
        assert _refused_hostname(excinfo.value) == "github.com"

    def test_device_flow_poll_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        from headroom import copilot_auth

        with pytest.raises(OfflineEgressBlocked):
            copilot_auth.poll_copilot_device_authorization("device-code")

    def test_token_exchange_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        from headroom import copilot_auth

        with pytest.raises(OfflineEgressBlocked) as excinfo:
            copilot_auth.CopilotTokenProvider._exchange_token_sync({"Authorization": "token x"})
        assert "HEADROOM_OFFLINE" in str(excinfo.value)

    def test_user_info_lookup_is_not_swallowed(self, offline: None, no_sockets: None) -> None:
        """`_fetch_copilot_user_info` wraps its request in `except Exception`
        and returns None, which is right for "GitHub is down" and wrong for
        "the operator air-gapped this box": a None here is read as "this token
        is not a Copilot token" and sends the caller down a different path."""
        from headroom import copilot_auth

        with pytest.raises(OfflineEgressBlocked):
            copilot_auth._fetch_copilot_user_info("gho_sometoken")

    def test_the_shared_helper_guards_even_an_unguarded_caller(
        self, offline: None, no_sockets: None
    ) -> None:
        """The backstop, exercised directly: a future fifth call site that
        forgets its own guard still cannot open a socket."""
        from urllib import request as urllib_request

        from headroom import copilot_auth

        with pytest.raises(OfflineEgressBlocked) as excinfo:
            copilot_auth._urlopen(urllib_request.Request("https://api.github.com/x"), timeout=1.0)
        assert _refused_hostname(excinfo.value) == "api.github.com"


class TestSubscriptionPollersRefuseLegibly:
    """The three subscription pollers.

    These run on a timer inside the proxy, so "refuse" cannot mean "raise".
    An un-caught BaseException out of a background task surfaces as "Task
    exception was never retrieved" at whatever point the GC gets to it — a
    traceback with no explanation and no timestamp anyone can correlate. But it
    also cannot mean "return quietly": a usage panel that silently stops
    updating is the confusion this switch was meant to end.

    So each one catches the refusal specifically, reports it once at WARNING
    with the switch named, and returns its ordinary "no data" value.
    """

    def test_anthropic_poller_returns_none_and_says_why(
        self, offline: None, no_sockets: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        import asyncio

        from headroom.offline import _REPORTED_REFUSALS
        from headroom.subscription.client import SubscriptionClient

        _REPORTED_REFUSALS.clear()
        with caplog.at_level("WARNING"):
            result = asyncio.run(SubscriptionClient().fetch(token="oauth-token"))
        assert result is None
        assert "HEADROOM_OFFLINE" in caplog.text
        assert "subscription" in caplog.text.lower()

    def test_codex_poller_does_not_raise_out_of_its_task(
        self, offline: None, no_sockets: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        import asyncio

        from headroom.offline import _REPORTED_REFUSALS
        from headroom.subscription import codex_rate_limits

        _REPORTED_REFUSALS.clear()
        with caplog.at_level("WARNING"):
            asyncio.run(
                codex_rate_limits._fetch_and_store_usage(
                    codex_rate_limits.CODEX_USAGE_URL, {"Authorization": "Bearer x"}
                )
            )
        assert "HEADROOM_OFFLINE" in caplog.text

    def test_codex_poller_is_not_even_scheduled(self, offline: None, no_sockets: None) -> None:
        """Cheap pre-check: an air-gapped proxy should not spawn a doomed task
        on every Codex request just to log the same refusal again."""
        import asyncio

        from headroom.subscription import codex_rate_limits

        async def run() -> bool:
            return codex_rate_limits.maybe_schedule_usage_poll(
                {"authorization": "Bearer x", "chatgpt-account-id": "acct"}
            )

        assert asyncio.run(run()) is False

    def test_copilot_quota_reports_into_its_own_error_slot(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        from headroom.offline import _REPORTED_REFUSALS
        from headroom.subscription.copilot_quota import _CopilotQuotaTracker

        # A token has to be discoverable or the poller returns before it would
        # ever have dialled, and the test would pass without exercising
        # anything.
        monkeypatch.setenv("GITHUB_TOKEN", "gho_test")
        _REPORTED_REFUSALS.clear()
        tracker = _CopilotQuotaTracker()
        asyncio.run(tracker._maybe_poll())
        assert "HEADROOM_OFFLINE" in (tracker._state.last_error or "")


class TestDoctorNetworkOffline:
    """`headroom doctor --network` and the TLS-error chain re-probe.

    Both live in ``proxy/tls_diagnostics.py``: a certificate-chain handshake
    plus an HTTP GET against hard-coded provider, HuggingFace and tiktoken
    hosts, and the same chain handshake again on the request path whenever an
    upstream fails TLS verification. Headroom opens every one of those
    connections on its own initiative, so the air-gap switch refuses them.
    """

    def test_endpoint_check_refuses_before_any_connection(
        self, offline: None, no_sockets: None
    ) -> None:
        from headroom.proxy import tls_diagnostics

        with pytest.raises(OfflineEgressBlocked) as caught:
            tls_diagnostics.probe_endpoint(
                "api.anthropic.com", "https://api.anthropic.com/v1/models"
            )
        assert _refused_hostname(caught.value) == "api.anthropic.com"

    def test_doctor_reports_the_network_checks_as_skipped(
        self, offline: None, no_sockets: None
    ) -> None:
        from headroom.cli import doctor

        rows = doctor.network_checks(["https://llm.internal.example/v1"])
        assert [(row.name, row.status) for row in rows] == [("network", doctor.SKIP)]
        assert "HEADROOM_OFFLINE" in rows[0].summary

    def test_chain_probe_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        """Its own ``except Exception`` would hide a trapped connect as an
        ordinary probe error, so assert on the reason, not on "no raise"."""
        from headroom.proxy import tls_diagnostics

        info = tls_diagnostics.probe_presented_chain(
            "api.anthropic.com", use_cache=False, allow_private=True
        )
        assert info.reachable is False
        assert (info.error or "").startswith("skipped: HEADROOM_OFFLINE")

    def test_tls_failure_is_still_explained_without_the_reprobe(
        self, offline: None, no_sockets: None
    ) -> None:
        import ssl

        from headroom.proxy import tls_diagnostics

        exc = ssl.SSLCertVerificationError(1, "certificate verify failed")
        message = tls_diagnostics.describe_upstream_failure(
            exc, "https://offline-reprobe.example/v1/messages"
        )
        assert message is not None
        assert "could not verify the TLS certificate for offline-reprobe.example" in message


class TestInstallDownloadsOffline:
    """`headroom install`'s release download.

    `binaries.py` already had `HEADROOM_BINARIES_OFFLINE`, which is exactly the
    kind of second, differently-named flag an operator should not have to
    discover after setting an air-gap switch.
    """

    def test_release_binary_download_opens_no_socket(
        self, offline: None, no_sockets: None, tmp_path: Path
    ) -> None:
        from headroom import binaries

        with pytest.raises(OfflineEgressBlocked) as excinfo:
            binaries._download(
                "https://github.com/headroomlabs-ai/headroom/releases/download/v1/x",
                tmp_path / "x",
                progress=False,
            )
        assert _refused_hostname(excinfo.value) == "github.com"

    def test_the_binaries_specific_switch_still_wins_first(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Adding the air-gap guard must not change what a user of the narrow
        flag already sees."""
        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        monkeypatch.setenv("HEADROOM_BINARIES_OFFLINE", "1")
        from headroom import binaries

        with pytest.raises(binaries.OfflineError):
            binaries._download("https://example.invalid/x", tmp_path / "x", progress=False)


class TestEvalDownloadsOffline:
    def test_bfcl_dataset_download_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        from headroom.evals import datasets

        with pytest.raises(OfflineEgressBlocked) as excinfo:
            datasets.load_bfcl(n=1)
        assert _refused_hostname(excinfo.value) == "huggingface.co"


class TestEvalRunnerLocalProvider:
    """Devin: the before/after runner refused its local Ollama provider."""

    def test_ollama_is_not_refused(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys

        from headroom.evals.runners.before_after import BeforeAfterRunner, LLMConfig

        monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(Client=lambda: "ollama"))
        runner = BeforeAfterRunner.__new__(BeforeAfterRunner)
        runner.llm_config = LLMConfig(provider="ollama")
        assert runner._init_llm_client() == "ollama"

    def test_a_hosted_provider_is_still_refused(self, offline: None, no_sockets: None) -> None:
        from headroom.evals.runners.before_after import BeforeAfterRunner, LLMConfig

        runner = BeforeAfterRunner.__new__(BeforeAfterRunner)
        runner.llm_config = LLMConfig(provider="openai")
        with pytest.raises(OfflineEgressBlocked):
            runner._init_llm_client()


class TestLearnAndMemoryEvalOffline:
    """`headroom learn` and the memory evals reach their LLM through litellm,
    and the LoCoMo loader downloads with urlretrieve. None of them consulted
    the switch (#4338). litellm is replaced by a recorder so a refused path
    is seen to stop before the request, not just to raise somewhere."""

    @pytest.fixture
    def litellm_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
        import sys

        calls: list[dict] = []
        fake = SimpleNamespace(
            completion=lambda **kwargs: calls.append(kwargs),
            suppress_debug_info=False,
        )
        monkeypatch.setitem(sys.modules, "litellm", fake)
        return calls

    def test_learn_analysis_is_refused(
        self, offline: None, no_sockets: None, litellm_calls: list[dict]
    ) -> None:
        from headroom.learn import analyzer

        with pytest.raises(OfflineEgressBlocked) as excinfo:
            analyzer._call_llm("digest", "claude-sonnet-4-6")
        assert _refused_hostname(excinfo.value) == "api.anthropic.com"
        assert litellm_calls == []

    @pytest.fixture
    def cli_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Record the provider-CLI delegate and fail on any spawned process."""
        from headroom.learn import analyzer

        calls: list[str] = []

        def no_process(*args: object, **kwargs: object) -> None:
            raise AssertionError(f"learn spawned a provider CLI: {args!r}")

        def fake_cli(digest: str, model: str, on_progress: object = None) -> dict:
            calls.append(model)
            return {"context_file_rules": []}

        monkeypatch.setattr(analyzer, "_call_cli_llm", fake_cli)
        monkeypatch.setattr(analyzer, "Popen", no_process)
        monkeypatch.setattr(analyzer, "run", no_process)
        monkeypatch.setattr(analyzer.subprocess, "Popen", no_process)
        monkeypatch.setattr(analyzer.subprocess, "run", no_process)
        return calls

    @pytest.mark.parametrize("model", ["claude-cli", "gemini-cli", "codex-cli", "agy-cli"])
    def test_learn_cli_analysis_is_refused_before_the_cli_runs(
        self, offline: None, no_sockets: None, cli_calls: list[str], model: str
    ) -> None:
        from headroom.learn import analyzer

        assert model in analyzer._CLI_MODEL_IDS
        with pytest.raises(OfflineEgressBlocked, match=model):
            analyzer._call_llm("digest", model)
        assert cli_calls == []

    def test_learn_cli_analysis_still_runs_online(
        self, monkeypatch: pytest.MonkeyPatch, cli_calls: list[str]
    ) -> None:
        from headroom.learn import analyzer

        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        assert analyzer._call_llm("digest", "claude-cli") == {"context_file_rules": []}
        assert cli_calls == ["claude-cli"]

    def test_learn_verbosity_llm_judge_is_refused(
        self, offline: None, no_sockets: None, litellm_calls: list[dict]
    ) -> None:
        from headroom.cli import learn

        with pytest.raises(OfflineEgressBlocked):
            learn._make_llm_judge("gpt-4o")
        assert litellm_calls == []

    def test_memory_eval_answer_model_is_refused(
        self, offline: None, no_sockets: None, litellm_calls: list[dict]
    ) -> None:
        from headroom.cli import evals

        with pytest.raises(OfflineEgressBlocked):
            evals._run_memory_eval(
                n_conversations=1,
                categories=None,
                include_adversarial=False,
                top_k=10,
                f1_threshold=0.5,
                answer_model="gpt-4o",
                llm_judge=False,
                judge_provider="simple",
                judge_model="gpt-4o",
                output=None,
                no_extract=True,
                extraction_model="gpt-4o-mini",
                pass_all=False,
                parallel=1,
                debug=False,
            )
        assert litellm_calls == []

    def test_memory_eval_litellm_judge_is_refused(
        self, offline: None, no_sockets: None, litellm_calls: list[dict]
    ) -> None:
        from headroom.evals.memory.judge import create_litellm_judge

        with pytest.raises(OfflineEgressBlocked):
            create_litellm_judge(model="gpt-4o")
        assert litellm_calls == []

    def test_memory_eval_extraction_is_refused(
        self, offline: None, no_sockets: None, litellm_calls: list[dict]
    ) -> None:
        from headroom.evals.memory.runner import LoCoMoEvaluator

        evaluator = LoCoMoEvaluator()
        with pytest.raises(OfflineEgressBlocked):
            evaluator._extract_memories_from_session("A: hi", "1 May 2023", "A", "B")
        assert litellm_calls == []

    def test_memory_eval_v2_save_and_answer_are_refused(
        self, offline: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        from headroom.evals.memory import runner_v2

        calls: list[dict] = []
        monkeypatch.setattr(
            runner_v2, "litellm", SimpleNamespace(completion=lambda **kw: calls.append(kw))
        )
        evaluator = runner_v2.LoCoMoEvaluatorV2()
        conversation = SimpleNamespace(speaker_a="A", speaker_b="B", sessions=[])
        with pytest.raises(OfflineEgressBlocked):
            asyncio.run(evaluator._replay_conversation(conversation))
        with pytest.raises(OfflineEgressBlocked):
            asyncio.run(evaluator._answer_question(SimpleNamespace(question="Who?"), conversation))
        assert calls == []

    def test_locomo_download_opens_no_socket(
        self, offline: None, no_sockets: None, tmp_path: Path
    ) -> None:
        from headroom.evals.memory.locomo import download_locomo

        with pytest.raises(OfflineEgressBlocked) as excinfo:
            download_locomo(cache_dir=tmp_path)
        assert _refused_hostname(excinfo.value) == "raw.githubusercontent.com"
        assert not (tmp_path / "locomo10.json").exists()

    def test_a_cached_locomo_dataset_still_loads_offline(
        self, offline: None, no_sockets: None, tmp_path: Path
    ) -> None:
        from headroom.evals.memory.locomo import download_locomo

        cached = tmp_path / "locomo10.json"
        cached.write_text("[]", encoding="utf-8")
        assert download_locomo(cache_dir=tmp_path) == cached


class TestBedrockProfileDiscoveryOffline:
    """Building the Bedrock backend listed inference profiles through boto3
    without consulting the switch (#5143). boto3 is replaced by a recorder, so
    no AWS credential is read and no request is made."""

    def test_discovery_is_skipped_and_the_static_map_routes(
        self,
        offline: None,
        no_sockets: None,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import sys

        import headroom.offline

        # Imported with the switch on, so litellm's import-time pricing fetch
        # (a different path, pinned elsewhere) stays out of this test.
        from headroom.backends import litellm as backend_module

        sessions: list[dict] = []
        profile = {"inferenceProfileId": "eu.anthropic.claude-sonnet-4-20250514-v9:0"}
        bedrock = SimpleNamespace(
            list_inference_profiles=lambda **_: {"inferenceProfileSummaries": [profile]}
        )

        def session(**kwargs: object) -> SimpleNamespace:
            sessions.append(kwargs)
            return SimpleNamespace(client=lambda *_, **__: bedrock)

        monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(Session=session))
        monkeypatch.setattr(backend_module, "_bedrock_profiles_cache", {})
        monkeypatch.setattr(headroom.offline, "_REPORTED_REFUSALS", set())
        monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
        monkeypatch.delenv("HEADROOM_BEDROCK_MODEL_MAP", raising=False)

        def routed() -> str:
            backend = backend_module.LiteLLMBackend(provider="bedrock", region="eu-central-1")
            return backend.map_model_id("claude-sonnet-4-20250514")

        # Control: with the switch off the same stub IS reached, so the
        # silence below is the guard and not a stub nothing calls.
        monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
        assert routed() == "bedrock/eu.anthropic.claude-sonnet-4-20250514-v9:0"
        assert len(sessions) == 1

        monkeypatch.setattr(backend_module, "_bedrock_profiles_cache", {})
        monkeypatch.setenv("HEADROOM_OFFLINE", "1")
        with caplog.at_level("WARNING", logger=backend_module.logger.name):
            assert routed() == "bedrock/eu.anthropic.claude-sonnet-4-20250514-v1:0"
            assert routed() == "bedrock/eu.anthropic.claude-sonnet-4-20250514-v1:0"
        assert len(sessions) == 1, "boto3 was reached under HEADROOM_OFFLINE"
        refusals = [r.getMessage() for r in caplog.records if "HEADROOM_OFFLINE" in r.getMessage()]
        assert len(refusals) == 1, refusals
        assert "Bedrock inference-profile discovery" in refusals[0]
        assert not any("Failed to fetch" in r.getMessage() for r in caplog.records)


class TestHeadroomCloudCompressionOffline:
    """Both Headroom Cloud integrations.

    These are the only paths in the tree that ship the caller's prompt content
    to a Headroom-operated host. "Opt-in by configuration, so an air-gapped
    deployment would not have configured it" was the old reason for leaving
    them open, and it inverts the precedence: an operator who sets an air-gap
    switch is overriding earlier configuration on purpose.
    """

    def test_asgi_middleware_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        import asyncio

        from headroom.integrations.asgi import CompressionMiddleware

        middleware = CompressionMiddleware(app=None, api_key="hdr_test")
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            asyncio.run(middleware._cloud_compress([{"role": "user", "content": "x"}], "m"))
        assert _refused_hostname(excinfo.value) == "api.headroomlabs.ai"

    def test_litellm_callback_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        import asyncio

        from headroom.integrations.litellm_callback import HeadroomCallback

        callback = HeadroomCallback(api_key="hdr_test")
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            asyncio.run(callback._cloud_compress([{"role": "user", "content": "x"}], "m"))
        assert _refused_hostname(excinfo.value) == "api.headroomlabs.ai"


class TestCloudEmbeddersOffline:
    """The OpenAI embedders in the memory layer.

    Embedding a memory means sending its text to api.openai.com. Configured or
    not, that is Headroom putting the user's data on the wire, which is the
    distinction the whole policy turns on — unlike the Ollama embedder beside
    it, whose address comes from the operator and defaults to loopback.
    """

    def test_openai_embedder_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        pytest.importorskip("openai")
        from headroom.memory.adapters.embedders import OpenAIEmbedder

        embedder = OpenAIEmbedder(api_key="sk-test")
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            _ = embedder._async_client
        assert _refused_hostname(excinfo.value) == "api.openai.com"

    def test_direct_mem0_backend_opens_no_socket(self, offline: None, no_sockets: None) -> None:
        import asyncio

        from headroom.memory.backends.direct_mem0 import DirectMem0Adapter

        adapter = DirectMem0Adapter()
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            asyncio.run(adapter._ensure_initialized())
        assert _refused_hostname(excinfo.value) == "api.openai.com"

    def test_the_ollama_embedder_is_deliberately_untouched(
        self, offline: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The permitted `operator-endpoint` case, pinned as a behaviour.

        If a later change "tidies up" by guarding every embedder, the on-prem
        embedding setup an air-gapped deployment is most likely to be running
        stops working, and this says so before the customer does.
        """
        pytest.importorskip("httpx")
        import asyncio

        from headroom.memory.adapters.embedders import OllamaEmbedder

        embedder = OllamaEmbedder()
        client = asyncio.run(embedder._get_client())
        assert str(client.base_url).startswith("http://localhost:11434")


class TestFastembedWeightsOffline:
    """The fastembed relevance model.

    The reason this one stayed open was real: fastembed's constructor has no
    `local_files_only` flag to hang the guard on, so an unconditional guard
    would also refuse a warm, pre-seeded cache — which is precisely the setup
    an air-gapped deployment ships. `_load_text_embedding` makes the split by
    forcing HF_HUB_OFFLINE for a first, cache-only attempt.
    """

    @staticmethod
    def _fake_fastembed(monkeypatch: pytest.MonkeyPatch, *, cached: bool) -> list[str | None]:
        """Install a stub fastembed whose constructor honours HF_HUB_OFFLINE."""
        import sys

        seen: list[str | None] = []

        class _TextEmbedding:
            def __init__(self, **kwargs: object) -> None:
                seen.append(os.environ.get("HF_HUB_OFFLINE"))
                if os.environ.get("HF_HUB_OFFLINE") == "1" and not cached:
                    raise OSError("not cached locally")

        monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=_TextEmbedding))
        return seen

    def test_a_warm_cache_still_loads_offline(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.relevance import embedding

        seen = self._fake_fastembed(monkeypatch, cached=True)
        assert embedding._load_text_embedding({"model_name": "m"}) is not None
        assert seen == ["1"], "the cache-only attempt must force HF_HUB_OFFLINE"

    def test_a_cold_cache_refuses_instead_of_dialling(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from headroom.relevance import embedding

        self._fake_fastembed(monkeypatch, cached=False)
        with pytest.raises(OfflineEgressBlocked) as excinfo:
            embedding._load_text_embedding({"model_name": "m"})
        assert _refused_hostname(excinfo.value) == "huggingface.co"

    def test_the_env_var_is_restored(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        from headroom.relevance import embedding

        self._fake_fastembed(monkeypatch, cached=True)
        embedding._load_text_embedding({"model_name": "m"})
        assert os.environ["HF_HUB_OFFLINE"] == "0"

    def test_an_already_imported_hub_is_forced_offline_too(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Devin: huggingface_hub reads HF_HUB_OFFLINE once, at import. If it
        was imported while the variable was unset, flipping the env var alone
        leaves the Hub online for the "cache-only" attempt."""
        import sys

        from huggingface_hub import constants as hf_constants

        from headroom.relevance import embedding

        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)

        class _TextEmbedding:
            def __init__(self, **kwargs: object) -> None:
                if not hf_constants.HF_HUB_OFFLINE:
                    raise SocketOpened("cache-only attempt would have reached the Hub")

        monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=_TextEmbedding))
        assert embedding._load_text_embedding({"model_name": "m"}) is not None
        assert hf_constants.HF_HUB_OFFLINE is False, "the constant must be restored"

    def test_the_scorer_reports_a_model_not_an_air_gap_type(
        self, offline: None, no_sockets: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Same translation the Kompress and ONNX loaders do: public weights
        are not data leaving the box, so the caller should hear "this model is
        unavailable, and here is why" rather than a BaseException it has never
        seen."""
        from headroom.relevance.embedding import EmbeddingScorer

        self._fake_fastembed(monkeypatch, cached=False)
        scorer = EmbeddingScorer(model_name="m")
        with pytest.raises(RuntimeError) as excinfo:
            scorer._get_model()
        assert "unavailable" in str(excinfo.value)
        assert "HEADROOM_OFFLINE" in str(excinfo.value)


class TestCliTranslatesTheRefusal:
    """The refusal has to arrive as a sentence, not a stack trace.

    `OfflineEgressBlocked` is a BaseException so that no `except Exception`
    can downgrade it — which also means Click's own error handling, which
    knows only about ClickException and Abort, would have printed a traceback
    ending in a type the operator has never heard of. One translation at the
    outermost boundary fixes that for every subcommand at once.
    """

    def test_a_refusal_becomes_a_click_error(self, offline: None, no_sockets: None) -> None:
        import click
        from click.testing import CliRunner

        from headroom.cli.main import OfflineAwareGroup

        @click.group(cls=OfflineAwareGroup)
        def cli() -> None:
            pass

        @cli.command()
        def dial() -> None:
            guard_egress("widget sync", "https://widgets.example.com")

        result = CliRunner().invoke(cli, ["dial"])
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "HEADROOM_OFFLINE" in result.output
        assert "widget sync" in result.output
        assert "Traceback" not in result.output

    def test_the_real_cli_group_uses_it(self) -> None:
        from headroom.cli.main import OfflineAwareGroup, main

        assert isinstance(main, OfflineAwareGroup), (
            "headroom.cli.main.main is no longer an OfflineAwareGroup, so an "
            "air-gap refusal reaches the operator as a traceback again"
        )


# ──────────────────────────────── meta-test ─────────────────────────────────
#
# The per-path tests above only cover the paths we already know about. This
# half is the standing guarantee: a NEW egress path cannot land without either
# calling the guard or being written into the allowlist with a reason.
#
# It decides per **egress site**, not per file. The first cut of this test
# skipped any file whose text contained "guard_egress" anywhere — including in
# a docstring — which made every allowlist count unreachable for guarded files
# and let a second, unguarded client slip into an already-guarded module. The
# scan is therefore built on the AST (so comments and docstrings cannot vouch
# for anything) and a site counts as guarded only when a guard_egress call
# DOMINATES it: same block or an enclosing block, textually earlier, in the
# same function. A guard in a sibling branch, in a nested function, or in an
# except: arm the site does not sit in is not a guard for that site.


@dataclass(frozen=True)
class _Site:
    """One place that can open an outbound connection."""

    line: int
    text: str
    callee: str
    guarded: bool


# Callee names, resolved back through the module's imports, that can open a
# connection. Matched against the whole dotted name, so ``self.client.post``
# does not match ``requests.post`` and a local variable named ``urlopen`` does.
#
# "Resolved back through the imports" is load-bearing and was the scanner's
# second blind spot. It matched the text ``ast.unparse`` produced, which is
# whatever local name the module bound — so ``import httpx as h`` followed by
# ``h.Client()`` was invisible, and so was the real case in
# ``headroom/copilot_auth.py``: ``from urllib import request as urllib_request``
# makes every GitHub call render as ``urllib_request.urlopen``, which this
# pattern never matched. A scanner that can be defeated by a rename is a
# scanner that reports what people happened to type. :func:`_canonical_callee`
# rewrites the leading name through the module's own import table first.
_EGRESS_CALLEES = re.compile(
    r"""^(?:
        httpx\.(?:Async)?Client                        # httpx sync/async client
      | httpx\.(?:get|post|put|patch|delete|head|request|stream)  # module-level verbs
      | requests\.(?:get|post|put|patch|delete|head|request|Session)
      | (?:urllib\.request\.)?urlopen | _urlopen       # urllib, bare or wrapped
      | (?:urllib\.request\.)?urlretrieve              # urllib file download
      | aiohttp\.ClientSession
      | urllib3\.PoolManager
      | (?:huggingface_hub\.)?hf_hub_download          # the Python half of the HF fetch
      | (?:huggingface_hub\.)?snapshot_download        # whole-repo HF fetch
      | (?:[\w.]+\.)?from_pretrained                   # transformers/tokenizers loaders
      | (?:sentence_transformers\.)?(?:SentenceTransformer|CrossEncoder|SparseEncoder)
      | (?:datasets\.)?load_dataset                     # HF datasets (eval harness)
      | (?:fastembed\.)?TextEmbedding                  # fastembed pulls ONNX weights from HF
      | OTLP(?:Metric|Span|Log)Exporter                # OTEL export, incl. its background timer
      | (?:openai\.)?(?:Async)?(?:OpenAI|AzureOpenAI)  # provider SDKs build their own
      | (?:anthropic\.)?(?:Async)?Anthropic(?:Bedrock|Vertex)?
      | litellm\.a?completion                          # litellm-routed provider calls
      | tiktoken\.(?:get_encoding|encoding_for_model)  # vocab download on a cache miss
      | boto3\.(?:Session|client|resource)             # AWS SDK: every client starts here
      | _call_cli_llm                                  # learn's provider CLIs call their APIs
    )$""",
    re.VERBOSE,
)

# Statement fields that hold a nested block. ``handlers``/``cases`` hold nodes
# that own a block rather than a block, so they are unwrapped separately.
_BLOCK_OWNERS: tuple[type, ...] = (ast.excepthandler,) + (
    (ast.match_case,) if hasattr(ast, "match_case") else ()
)

# A position in the statement tree: one (block identity, index) pair per level
# of nesting. Comparing two of these is how dominance is decided.
_Chain = tuple[tuple[int, int], ...]


def _child_blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """Yield the statement lists nested directly inside ``node``."""
    for _field, value in ast.iter_fields(node):
        if not isinstance(value, list) or not value:
            continue
        if isinstance(value[0], ast.stmt):
            yield value  # type: ignore[misc]
        else:
            for item in value:
                if isinstance(item, _BLOCK_OWNERS):
                    yield from _child_blocks(item)


def _statement_chains(module: ast.Module) -> list[tuple[ast.stmt, _Chain]]:
    """Every statement in the module, paired with its position chain."""
    out: list[tuple[ast.stmt, _Chain]] = []

    def walk(block: list[ast.stmt], prefix: _Chain) -> None:
        for index, statement in enumerate(block):
            chain: _Chain = (*prefix, (id(block), index))
            out.append((statement, chain))
            for nested in _child_blocks(statement):
                walk(nested, chain)

    walk(module.body, ())
    return out


def _own_expressions(statement: ast.stmt) -> Iterator[ast.AST]:
    """Expression nodes belonging to ``statement`` itself, not to its block.

    Descending into nested statements here would attribute an inner call to
    the outer compound statement and give it the wrong position, which is what
    dominance is computed from.
    """
    stack: list[ast.AST] = []
    for _field, value in ast.iter_fields(statement):
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, ast.AST) and not isinstance(item, (ast.stmt, *_BLOCK_OWNERS)):
                stack.append(item)
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.stmt, *_BLOCK_OWNERS)):
                stack.append(child)


def _dominates(guard: _Chain, site: _Chain) -> bool:
    """True when a guard at ``guard`` always runs before a site at ``site``.

    The guard's own block must be the site's block or an ancestor of it, and
    the guard must come earlier in that block. That rejects, on purpose:

    * a guard inside an ``if``/``except``/nested ``def`` the site is not in —
      the guard's block is not on the site's ancestor chain;
    * a guard that appears later in the same block;
    * a guard anywhere in the file that simply shares a module with the site,
      which is all the first version of this test ever checked.

    It also (conservatively) rejects a guard that lives in a helper the site's
    function calls. That is the intended trade: the guard is cheap, and
    "somebody up the stack probably guards this" is how egress paths get lost.
    """
    if len(guard) > len(site):
        return False
    depth = len(guard) - 1
    if guard[:depth] != site[:depth]:
        return False
    guard_block, guard_index = guard[depth]
    site_block, site_index = site[depth]
    return guard_block == site_block and guard_index < site_index


def _import_aliases(module: ast.Module) -> dict[str, str]:
    """Map every name the module binds by import to its canonical dotted name.

    Collected from the whole tree, not just module level, because half the
    egress in this package is imported inside the function that uses it
    (``from openai import AsyncOpenAI`` in a property, ``import httpx`` in a
    method). Over-reach — an alias bound in one function applied to a name in
    another — is deliberate: it can only cause the scanner to look at MORE
    call sites, and a false positive here costs one allowlist entry while a
    false negative costs an air-gap guarantee.
    """
    aliases: dict[str, str] = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for name in node.names:
                # ``import urllib.request`` binds "urllib"; ``import httpx as h``
                # binds "h" -> "httpx".
                bound = name.asname or name.name.split(".")[0]
                aliases[bound] = name.name if name.asname else bound
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue  # relative import: not a third-party egress client
            for name in node.names:
                if name.name == "*":
                    continue
                aliases[name.asname or name.name] = f"{node.module}.{name.name}"
    return aliases


def _canonical_callee(name: str, aliases: dict[str, str]) -> str:
    """Rewrite a dotted call target through the module's import table."""
    head, _, rest = name.partition(".")
    target = aliases.get(head)
    if target is None:
        return name
    return f"{target}.{rest}" if rest else target


def _is_egress_call(call: ast.Call, aliases: dict[str, str]) -> str | None:
    """The matched callee name, or None when this call cannot leave the box."""
    try:
        raw = ast.unparse(call.func)
    except Exception:  # pragma: no cover - defensive
        return None
    canonical = _canonical_callee(raw, aliases)
    # The canonical name is the one the patterns are written against. The raw
    # name is still tried because a few egress classes are only ever named by
    # their leaf (the OTLP exporters live at a module path far too long and too
    # version-dependent to pin), and those are imported, so canonicalising
    # lengthens rather than normalises them.
    local_files_only = next(
        (keyword.value for keyword in call.keywords if keyword.arg == "local_files_only"),
        None,
    )
    if isinstance(local_files_only, ast.Constant) and local_files_only.value is True:
        # ``local_files_only=True`` is a pure cache lookup for every
        # HuggingFace loader: it raises rather than dialling, so it opens no
        # socket and needs no guard. Counting it would force a guard onto the
        # cache-hit path and break exactly the pre-seeded air-gapped deployment
        # we want to keep working. (The network fallback beside it still
        # counts.) Only the literal ``True`` qualifies: ``not allow_download``
        # is a download whenever the expression is false.
        return None
    if _EGRESS_CALLEES.match(canonical):
        return canonical
    if _EGRESS_CALLEES.match(raw):
        return raw
    if local_files_only is not None:
        # Any call that takes ``local_files_only`` and is not pinned to
        # ``True`` is a HuggingFace loader that can download, whatever the
        # callable is named — including one passed in as a parameter
        # (``loader(name, local_files_only=False)`` inside
        # ``onnx_runtime.hf_from_pretrained_local_first``). A name-based regex
        # alone would never see that indirection.
        return raw
    return None


def _python_egress_sites(source: str) -> list[_Site]:
    """Every egress site in one Python module, each marked guarded or not."""
    module = ast.parse(source)
    aliases = _import_aliases(module)
    lines = source.splitlines()
    guards: list[_Chain] = []
    candidates: list[tuple[ast.Call, str, _Chain]] = []

    for statement, chain in _statement_chains(module):
        for node in _own_expressions(statement):
            if not isinstance(node, ast.Call):
                continue
            try:
                func_name = ast.unparse(node.func)
            except Exception:  # pragma: no cover - defensive
                func_name = ""
            canonical = _canonical_callee(func_name, aliases)
            if "guard_egress" in (func_name.split(".")[-1], canonical.split(".")[-1]):
                guards.append(chain)
                continue
            callee = _is_egress_call(node, aliases)
            if callee is not None:
                candidates.append((node, callee, chain))

    sites: list[_Site] = []
    for node, callee, chain in candidates:
        guarded = any(_dominates(guard, chain) for guard in guards)
        text = lines[node.lineno - 1].strip() if node.lineno <= len(lines) else ""
        sites.append(_Site(line=node.lineno, text=text, callee=callee, guarded=guarded))
    return sorted(sites, key=lambda site: site.line)


# Every file below has at least one egress site that does NOT call
# guard_egress. There are exactly five reasons that can be true and still be
# correct, and the category prefix has to be one of them:
#
#   loopback          talks only to 127.0.0.1 / the operator's own local proxy.
#                     It never leaves the box, so the air-gap switch has
#                     nothing to protect.
#   gated             an is_offline() check upstream makes this code
#                     unreachable, so the connection is never built. Routing it
#                     through guard_egress as well would be redundant.
#   user-traffic      the caller's own request being forwarded to the upstream
#                     the operator configured — the proxy's actual job, and
#                     the reason an air-gapped deployment runs one at all.
#   operator-endpoint Headroom dialling an address that comes entirely from
#                     operator configuration and defaults to loopback. Exactly
#                     one thing qualifies today (the Ollama embedder). A
#                     hard-coded internet host may never hide behind this.
#   cache-only        the call provably cannot reach the network because the
#                     surrounding code forces the HuggingFace stack offline for
#                     its duration; the network fallback beside it IS guarded.
#
# There is deliberately NO "known violation" category. The first version of
# this allowlist had one — `unguarded`, "out of scope for A-2" — and it held
# nine files including Copilot auth, three subscription pollers, the release
# binary and codebase-memory-mcp downloads, the eval dataset fetch and both
# Headroom Cloud compression integrations. Recording that a switch does not do
# what it says is not the same as making it do it, and an allowlist that can
# absorb a violation stops being a list of exceptions and becomes a list of
# bugs nobody has to fix. Those nine are now guarded; the category is gone;
# `test_no_category_permits_a_known_violation` keeps it gone.
#
# Value is (number of UNGUARDED egress sites in the file, reason). Guarded
# sites are not counted and do not need an entry, so a file can legitimately
# appear here and still route some of its egress through the chokepoint. The
# count is part of the assertion: adding a second unguarded client to a listed
# file trips this test, and so does adding one to a file that is fully guarded
# today — that file simply has no entry, so the new site is unallowlisted.
# The complete set of reasons an egress site may skip the guard. Pinned by
# `test_no_category_permits_a_known_violation`; see the comment above.
_PERMITTED_CATEGORIES = frozenset(
    {"loopback", "gated", "user-traffic", "operator-endpoint", "cache-only"}
)

_EGRESS_ALLOWLIST: dict[str, tuple[int, str]] = {
    "proxy/gateway_replicas.py": (
        1,
        "user-traffic: forwarding a gateway's response half (the provider "
        "response for a turn this deployment is serving) to the Headroom "
        "replica that owns the turn. Off unless the operator sets both "
        "HEADROOM_REPLICA_URL and HEADROOM_REPLICA_URL_ALLOW; the host must be "
        "on that allowlist, and Headroom ships no default host. Refusing it "
        "under HEADROOM_OFFLINE would break an air-gapped multi-replica "
        "deployment without stopping any internet egress.",
    ),
    "proxy/tls_diagnostics.py": (
        2,
        "user-traffic: the proxy forwarding the caller's request to the "
        "upstream they configured. Blocking this would break every air-gapped "
        "deployment that points Headroom at an on-prem model endpoint, which "
        "is the main reason such a deployment exists. The construction moved "
        "from proxy/server.py's _new_upstream_client into the "
        "build_no_proxy_ipv6_async_client factory (#5404), which builds both "
        "shared upstream clients (HTTP/2 and HTTP/1.1) and their watchdog "
        "replacements. The two counted sites are its plain-client paths "
        "(explicit proxy/mounts, and no bracketed exclusions); the "
        "bracketed-IPv6 subclass path in the same factory builds the same "
        "user-traffic client.",
    ),
    "backends/litellm.py": (
        6,
        "user-traffic: LiteLLMBackend's send/stream paths (Anthropic and "
        "OpenAI shaped) forward the caller's request to the provider the "
        "operator configured as the proxy backend (Bedrock, Vertex, "
        "OpenRouter, ...). Same role as the proxy's own forwarding above. "
        "Two of the six are the boto3 session in _bedrock_count_tokens, which "
        "answers the caller's own /v1/messages/count_tokens request from that "
        "same backend. Inference-profile discovery in the same file is "
        "Headroom's own call and IS guarded.",
    ),
    "telemetry/session.py": (
        1,
        "gated: the beacon upload is reached only via is_telemetry_enabled(), "
        "which returns False when is_offline(). See headroom/telemetry/beacon.py.",
    ),
    "telemetry/reporter.py": (
        1,
        "gated: UsageReporter is only constructed and started when "
        "`not (config.offline or is_offline())` — see the license-key branch "
        "in headroom/proxy/server.py.",
    ),
    "install/health.py": (
        1,
        "loopback: readiness/health probes against the operator's own proxy "
        "URL, used by the installers and `headroom doctor`.",
    ),
    "cli/wrap.py": (
        2,
        "loopback: both sites are hard-coded http://127.0.0.1:<port> calls to "
        "the locally running proxy (/health and /admin/runtime-env).",
    ),
    "cli/learn.py": (
        2,
        "loopback: both sites are hard-coded http://127.0.0.1:<port> calls to "
        "the locally running proxy (/health and /admin/runtime-env).",
    ),
    "cli/mcp.py": (
        1,
        "loopback: `headroom mcp status` probing <proxy_url>/health, which is "
        "the operator's own local proxy (defaults to 127.0.0.1:8787).",
    ),
    "providers/copilot/wrap.py": (
        1,
        "loopback: hard-coded http://127.0.0.1:<port>/health on the local proxy.",
    ),
    "testing/harness.py": (
        1,
        "loopback: the test harness waiting for its own subprocess proxy on "
        "127.0.0.1 to become ready. Test-only code.",
    ),
    "ccr/mcp_server.py": (
        3,
        "loopback: retrieval and liveness calls against the operator's local "
        "proxy_url (defaults to 127.0.0.1). The MCP server is a sidecar to the "
        "proxy, not an internet client.",
    ),
    "memory/adapters/embedders.py": (
        1,
        "operator-endpoint: OllamaEmbedder against the base_url the operator "
        "configured, defaulting to http://localhost:11434. Headroom ships no "
        "internet host for this path, and refusing it would break the on-prem "
        "embedding setup an air-gapped deployment is most likely to run. The "
        "OpenAI embedder in the same file reaches api.openai.com and IS "
        "guarded; so are the HuggingFace fetches, via "
        "onnx_runtime.hf_hub_download_local_first.",
    ),
    "evals/datasets.py": (
        1,
        "cache-only: the first load_dataset in load_hf_dataset runs only "
        "under is_offline(), with datasets.config.HF_HUB_OFFLINE and "
        "huggingface_hub's HF_HUB_OFFLINE constant both forced to True for "
        "its duration, so a pre-seeded eval dataset loads from the cache and a "
        "cold one raises without opening a socket. The network load below it "
        "calls guard_egress first.",
    ),
    "tokenizers/tiktoken_counter.py": (
        1,
        "cache-only: the bounded loader's tiktoken.get_encoding reads the "
        "vocabulary from tiktoken's cache. tiktoken downloads only on a miss, "
        "through tiktoken.load.read_file, which _install_read_file_guard wraps "
        "with guard_egress for the duration of Headroom's own loads, so a "
        "pre-seeded TIKTOKEN_CACHE_DIR loads offline and a cold cache is "
        "refused before a socket exists. If a tiktoken version has no "
        "load.read_file, the load is refused outright under the switch.",
    ),
    "relevance/embedding.py": (
        2,
        "cache-only: the first of the two fastembed loads in "
        "_load_text_embedding runs with HF_HUB_OFFLINE forced to 1, so "
        "huggingface_hub resolves from the local cache or raises without "
        "opening a socket. The network retry directly below it calls "
        "guard_egress, which is why a pre-seeded air-gapped host still loads "
        "the model and a cold one refuses instead of dialling. The load in "
        "_load_default_model runs under the same forced HF_HUB_OFFLINE and "
        "passes specific_model_path, which fastembed loads without any Hub "
        "lookup; its files come through hf_hub_download_local_first, guarded "
        "on the miss.",
    ),
}


def _python_sites_by_file() -> dict[str, list[_Site]]:
    """Map ``headroom/``-relative path -> egress sites, guarded or not."""
    found: dict[str, list[_Site]] = {}
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # pragma: no cover - defensive
            continue
        try:
            sites = _python_egress_sites(source)
        except SyntaxError:  # pragma: no cover - defensive
            continue
        if sites:
            found[path.relative_to(PACKAGE_ROOT).as_posix()] = sites
    return found


def _unguarded_by_file() -> dict[str, list[_Site]]:
    out = {}
    for relpath, sites in _python_sites_by_file().items():
        unguarded = [site for site in sites if not site.guarded]
        if unguarded:
            out[relpath] = unguarded
    return out


def _render(relpath: str, sites: list[_Site], *, root: str = "headroom") -> str:
    shown = "\n".join(f"        line {site.line}: {site.text}" for site in sites)
    return f"  {root}/{relpath}\n{shown}"


_RESOLUTIONS = (
    "\n\nHEADROOM_OFFLINE=1 is documented as an air-gap switch, so every path "
    "that opens a connection must either:\n"
    "  1. call guard_egress(purpose, destination) BEFORE the client is "
    "constructed, in a position that dominates the call site (same block or "
    "an enclosing one, earlier in that block), or\n"
    "  2. be added to the allowlist in this file with a written reason under "
    "one of the five permitted categories (loopback / gated / user-traffic / "
    "operator-endpoint / cache-only) and the number of UNGUARDED egress sites "
    "in the file. There is no category for 'known violation': if the path can "
    "dial the internet under HEADROOM_OFFLINE, it is a bug, not an entry.\n"
    "Do not silence this by widening the regex, and do not rely on a guard "
    "somewhere else in the same file — it has to dominate the site."
)


class TestEgressChokepointCoverage:
    """Fails when someone adds an outbound client that nothing checked.

    The failure message names the file and the exact lines, and tells the
    author the two acceptable resolutions, so the test is a code-review aid
    rather than a puzzle.
    """

    def test_every_egress_site_is_guarded_or_allowlisted(self) -> None:
        problems: list[str] = []
        unguarded = _unguarded_by_file()
        for relpath, sites in unguarded.items():
            entry = _EGRESS_ALLOWLIST.get(relpath)
            if entry is None:
                problems.append(
                    _render(relpath, sites) + "\n        (not guarded, not allowlisted)"
                )
                continue
            expected, _reason = entry
            if len(sites) != expected:
                problems.append(
                    _render(relpath, sites)
                    + f"\n        (allowlist records {expected} unguarded egress "
                    f"site(s), found {len(sites)})"
                )

        assert not problems, (
            "New or changed outbound egress found in headroom/.\n\n"
            + "\n".join(problems)
            + _RESOLUTIONS
        )

    def test_allowlist_has_no_stale_entries(self) -> None:
        """A stale entry is worse than a missing one: it reads as a reviewed
        decision about code that no longer exists, and it hides the next real
        addition to that file behind a count that was never re-checked."""
        unguarded = _unguarded_by_file()
        stale = sorted(set(_EGRESS_ALLOWLIST) - set(unguarded))
        assert not stale, (
            "allowlist entries no longer have any UNGUARDED egress site; "
            f"delete them (or they were just fixed — delete them anyway): {stale}"
        )

    def test_allowlist_reasons_are_written_out(self) -> None:
        """Guards the guard: an entry with an empty or placeholder reason is an
        exemption nobody justified."""
        for relpath, (count, reason) in _EGRESS_ALLOWLIST.items():
            assert count > 0, f"{relpath}: egress-site count must be positive"
            assert len(reason) >= 40, f"{relpath}: allowlist reason is too thin to review"
            assert reason.split(":")[0] in _PERMITTED_CATEGORIES, (
                f"{relpath}: reason must start with one of the permitted "
                f"categories {sorted(_PERMITTED_CATEGORIES)}, got {reason!r}"
            )

    def test_no_category_permits_a_known_violation(self) -> None:
        """The category list itself is the thing under review here.

        The first version of this allowlist carried an `unguarded` category
        meaning "yes, this really does dial the internet under
        HEADROOM_OFFLINE, and we are writing that down instead of fixing it".
        Nine files sat in it, including GitHub Copilot auth, three subscription
        pollers, two binary downloads and both Headroom Cloud compression
        integrations — the Headroom-initiated traffic an operator sets an
        air-gap switch specifically to stop.

        A table that can absorb a violation turns a policy into a changelog.
        So the permitted categories are pinned by name: each of the five states
        a reason the connection is either impossible or is not Headroom phoning
        home, and adding a sixth that means "we know, and we left it" has to be
        a deliberate edit to this test with a reviewer looking at it.
        """
        assert _PERMITTED_CATEGORIES == {
            "loopback",
            "gated",
            "user-traffic",
            "operator-endpoint",
            "cache-only",
        }, (
            "the permitted allowlist categories changed. Every one of them has "
            "to mean 'this connection cannot leave the box' or 'this is not "
            "Headroom-initiated traffic'. A category that means 'reachable "
            "under HEADROOM_OFFLINE, out of scope' is what this test exists to "
            "refuse — guard the path instead."
        )
        for relpath, (_count, reason) in _EGRESS_ALLOWLIST.items():
            assert "out of scope" not in reason.lower(), (
                f"{relpath}: 'out of scope' is not a reason an operator can "
                "act on. Guard the path or state which permitted category "
                "makes the connection legitimate."
            )

    def test_the_guarded_paths_are_actually_seen_as_guarded(self) -> None:
        """The scanner has to recognise the guards this PR added, or "no
        unguarded sites" would be a vacuous pass for those files."""
        sites = _python_sites_by_file()
        for relpath in (
            "transforms/kompress_remote.py",
            "observability/metrics.py",
            "onnx_runtime.py",
            "tokenizers/huggingface.py",
            "evals/datasets.py",
        ):
            assert relpath in sites, f"{relpath} has no detected egress site at all"
            assert any(site.guarded for site in sites[relpath]), (
                f"{relpath} routes through guard_egress but the scanner does not "
                "see any site as guarded — the dominance check has drifted"
            )


# ───────────────── the meta-test's own dominance rules ──────────────────────


class TestSiteScannerRules:
    """Tests for the scanner itself.

    The defect this replaces was not a missing rule, it was a rule that never
    ran: a file-wide ``"guard_egress" in source`` check meant the word in a
    docstring exempted the whole module. A meta-test nobody tests is just a
    comment, so each bypass that was demonstrated against the old version is
    pinned here.
    """

    def test_a_tiktoken_vocab_load_is_an_egress_site(self) -> None:
        """tiktoken downloads its vocabulary on a cache miss, so a load
        counts as a site, also when imported under another name."""
        source = (
            "import tiktoken\n"
            "from tiktoken import encoding_for_model as efm\n"
            "a = tiktoken.get_encoding('cl100k_base')\n"
            "b = efm('gpt-4o')\n"
        )
        sites = _python_egress_sites(source)
        assert [site.callee for site in sites] == [
            "tiktoken.get_encoding",
            "tiktoken.encoding_for_model",
        ]

    def test_a_guard_in_a_docstring_guards_nothing(self) -> None:
        source = '"""This module would call guard_egress if it were real."""\nimport httpx\nc = httpx.Client()\n'
        sites = _python_egress_sites(source)
        assert [site.guarded for site in sites] == [False]

    def test_a_second_client_in_a_guarded_file_is_unguarded(self) -> None:
        source = (
            "def one():\n"
            "    guard_egress('a', 'b')\n"
            "    return httpx.Client()\n"
            "\n"
            "def two():\n"
            "    return httpx.Client()\n"
        )
        sites = _python_egress_sites(source)
        assert [site.guarded for site in sites] == [True, False]

    def test_a_guard_in_a_sibling_branch_does_not_count(self) -> None:
        source = (
            "def f(flag):\n"
            "    if flag:\n"
            "        guard_egress('a', 'b')\n"
            "    return httpx.Client()\n"
        )
        assert [site.guarded for site in _python_egress_sites(source)] == [False]

    def test_a_guard_in_an_enclosing_block_does_count(self) -> None:
        source = (
            "def f(flag):\n"
            "    guard_egress('a', 'b')\n"
            "    if flag:\n"
            "        with open('x') as fh:\n"
            "            return httpx.Client()\n"
        )
        assert [site.guarded for site in _python_egress_sites(source)] == [True]

    def test_a_guard_in_a_nested_function_does_not_count(self) -> None:
        source = (
            "def f():\n"
            "    def inner():\n"
            "        guard_egress('a', 'b')\n"
            "    return httpx.Client()\n"
        )
        assert [site.guarded for site in _python_egress_sites(source)] == [False]

    def test_a_guard_after_the_site_does_not_count(self) -> None:
        source = "def f():\n    c = httpx.Client()\n    guard_egress('a', 'b')\n    return c\n"
        assert [site.guarded for site in _python_egress_sites(source)] == [False]

    def test_a_one_line_def_is_not_invisible(self) -> None:
        """The previous scanner skipped any line starting with ``def``/``async
        def`` to avoid counting a ``def _urlopen(...)`` wrapper, which also hid
        every egress packed onto a one-line body."""
        source = "def f(): return httpx.Client().post('https://x')\n"
        assert [site.guarded for site in _python_egress_sites(source)] == [False]

    def test_a_urlopen_wrapper_definition_is_still_not_a_call_site(self) -> None:
        source = "def _urlopen(url):\n    return urllib.request.urlopen(url)\n"
        sites = _python_egress_sites(source)
        assert [site.callee for site in sites] == ["urllib.request.urlopen"]

    def test_a_commented_out_client_is_not_a_site(self) -> None:
        source = "# c = httpx.Client()\nx = 1\n"
        assert _python_egress_sites(source) == []

    def test_a_cache_only_hf_download_is_not_a_site(self) -> None:
        source = (
            "def f():\n"
            "    a = hf_hub_download(r, f, local_files_only=True)\n"
            "    return hf_hub_download(r, f)\n"
        )
        sites = _python_egress_sites(source)
        assert [site.line for site in sites] == [3]

    def test_transformers_from_pretrained_is_a_site(self) -> None:
        source = (
            "from transformers import AutoModel\n"
            "def f(name):\n"
            "    return AutoModel.from_pretrained(name)\n"
        )
        assert [site.callee for site in _python_egress_sites(source)] == [
            "transformers.AutoModel.from_pretrained"
        ]

    def test_a_cache_only_from_pretrained_is_not_a_site(self) -> None:
        source = (
            "def f(name):\n    return AutoProcessor.from_pretrained(name, local_files_only=True)\n"
        )
        assert _python_egress_sites(source) == []

    def test_a_computed_local_files_only_is_still_a_site(self) -> None:
        """``local_files_only=not allow_download`` is a download whenever the
        expression is false — the Kompress encoder's exact unguarded shape."""
        source = (
            "def f(name, allow_download):\n"
            "    return AutoModel.from_pretrained(name, local_files_only=not allow_download)\n"
        )
        assert [site.guarded for site in _python_egress_sites(source)] == [False]

    def test_an_indirect_loader_is_caught_by_its_keyword(self) -> None:
        """A loader passed in as a parameter has no recognisable name; taking
        ``local_files_only`` at all is what marks it as a HuggingFace load."""
        source = (
            "def f(loader, name):\n"
            "    loader(name, local_files_only=True)\n"
            "    return loader(name, local_files_only=False)\n"
        )
        sites = _python_egress_sites(source)
        assert [(site.line, site.guarded) for site in sites] == [(3, False)]

    def test_a_guarded_remote_fallback_counts_as_guarded(self) -> None:
        source = (
            "def f(loader, name):\n"
            "    try:\n"
            "        return loader(name, local_files_only=True)\n"
            "    except OSError:\n"
            "        pass\n"
            "    guard_egress('model', 'huggingface.co')\n"
            "    return loader(name, local_files_only=False)\n"
        )
        assert [site.guarded for site in _python_egress_sites(source)] == [True]

    @pytest.mark.parametrize(
        "call",
        [
            "SentenceTransformer(name, device='cpu')",
            "snapshot_download(name)",
            "load_dataset(name, split='test')",
            "AutoTokenizer.from_pretrained(name, trust_remote_code=False)",
        ],
    )
    def test_other_hf_download_apis_are_sites(self, call: str) -> None:
        source = f"def f(name):\n    return {call}\n"
        assert [site.guarded for site in _python_egress_sites(source)] == [False]

    def test_a_method_named_post_is_not_requests_post(self) -> None:
        source = "def f(self):\n    return self.client.post('/x')\n"
        assert _python_egress_sites(source) == []

    def test_an_aliased_module_import_is_not_invisible(self) -> None:
        """``import httpx as h`` used to defeat the scanner completely.

        It matched the text ``ast.unparse`` produced, which is the local name,
        so a one-word rename hid an outbound client from a test whose entire
        job is to notice outbound clients.
        """
        source = "import httpx as h\n\ndef f():\n    return h.Client()\n"
        sites = _python_egress_sites(source)
        assert [site.callee for site in sites] == ["httpx.Client"]

    def test_an_aliased_from_import_is_not_invisible(self) -> None:
        """The real instance of the bug, from headroom/copilot_auth.py:
        ``from urllib import request as urllib_request`` makes every GitHub
        call in that module render as ``urllib_request.urlopen``, which the
        pattern never matched — so four Copilot auth call sites and the shared
        helper underneath them were all invisible."""
        source = (
            "from urllib import request as urllib_request\n"
            "\n"
            "def f(req):\n"
            "    return urllib_request.urlopen(req)\n"
        )
        sites = _python_egress_sites(source)
        assert [site.callee for site in sites] == ["urllib.request.urlopen"]

    def test_an_aliased_class_import_is_not_invisible(self) -> None:
        source = "from openai import AsyncOpenAI as AO\n\ndef f():\n    return AO()\n"
        sites = _python_egress_sites(source)
        assert [site.callee for site in sites] == ["openai.AsyncOpenAI"]

    def test_an_alias_bound_inside_a_function_still_resolves(self) -> None:
        """Half the egress in this package is imported inside the function
        that uses it, so import collection cannot stop at module level."""
        source = "def f():\n    import httpx as h\n\n    return h.AsyncClient()\n"
        sites = _python_egress_sites(source)
        assert [site.callee for site in sites] == ["httpx.AsyncClient"]

    def test_an_aliased_guard_still_counts_as_a_guard(self) -> None:
        """The rename defence has to cut both ways, or the fix for the blind
        spot becomes a new false positive."""
        source = (
            "import httpx\n"
            "from headroom.offline import guard_egress as ge\n"
            "\n"
            "def f():\n"
            "    ge('a', 'b')\n"
            "    return httpx.Client()\n"
        )
        assert [site.guarded for site in _python_egress_sites(source)] == [True]

    def test_canonicalisation_does_not_invent_an_alias(self) -> None:
        """Only names the module actually bound by import are rewritten.

        Without that constraint the rewrite would be a guess, and a guess that
        turns arbitrary locals into egress sites makes the allowlist grow for
        no reason — which is how a tripwire stops being read.
        """
        source = "def f(h):\n    return h.Client()\n"
        assert _python_egress_sites(source) == []

    def test_module_level_httpx_verbs_are_sites(self) -> None:
        source = "def f():\n    return httpx.get('https://x')\n"
        assert [site.callee for site in _python_egress_sites(source)] == ["httpx.get"]


# ───────────────── the documented claim vs the actual guarantee ─────────────

_AIR_GAP_DOCS = (
    "docs/metrics-technical-guide.md",
    "docs/content/docs/proxy.mdx",
    # Not a doc, but the same promise made to the same reader: the startup
    # banner an operator sees when they turn the switch on.
    "headroom/proxy/server.py",
)

# Phrases that promise a whole-process egress kill switch with no exceptions.
# The switch has four stated exceptions (see _EGRESS_ALLOWLIST), all of them
# either physically incapable of leaving the box or not Headroom-initiated, so
# these sentences are still wrong — an operator who reads one and skips the
# firewall rule has been told the wrong thing about forwarded upstream traffic.
_OVERCLAIMS = (
    "disables all outbound traffic",
    "disables all egress",
    "blocks all outbound",
    "hard-disable **all** egress",
    "hard-disables all egress",
    "no outbound traffic at all",
    "all outbound egress disabled",
)

# What an operator has to be told instead of the sentence above: which traffic
# survives the switch. Each doc must name the exceptions, not just the switch.
_REQUIRED_POLICY_TERMS = ("HEADROOM_OFFLINE", "upstream")


class TestDocsMatchTheGuarantee:
    """The docs and the allowlist have to agree about what the switch does.

    The change that introduced the chokepoint also strengthened
    `docs/metrics-technical-guide.md` to say `HEADROOM_OFFLINE=1` "disables all
    outbound traffic" — while its own allowlist recorded nine paths as
    reachable anyway, plus two Rust downloads and the Python HuggingFace fetch.
    Those nine are now guarded, but the sentence is *still* wrong, for a
    smaller and more permanent reason: the proxy goes on forwarding the
    caller's own requests to the operator's configured upstream, because that
    is what a proxy is. "All outbound traffic" is not a promise this switch can
    keep without ceasing to be a proxy.

    So this test has two halves. No doc may make the absolute claim, and every
    doc must state the exception that replaces it — otherwise the cheap way to
    pass the first half is to say nothing at all, which leaves the operator
    exactly as misinformed and with less to read.
    """

    def test_no_doc_makes_the_absolute_claim(self) -> None:
        for relative in _AIR_GAP_DOCS:
            text = (REPO_ROOT / relative).read_text(encoding="utf-8")
            for claim in _OVERCLAIMS:
                assert claim not in text, (
                    f"{relative} says {claim!r}. HEADROOM_OFFLINE refuses every "
                    "Headroom-initiated connection, but the proxy still "
                    "forwards the caller's own requests to the operator's "
                    "configured upstream — state that exception instead of "
                    "making a promise the switch cannot keep."
                )

    def test_every_doc_states_the_exception(self) -> None:
        """The cheap way to pass the test above is to delete the paragraph."""
        for relative in _AIR_GAP_DOCS:
            text = (REPO_ROOT / relative).read_text(encoding="utf-8")
            for term in _REQUIRED_POLICY_TERMS:
                assert term in text, (
                    f"{relative} no longer states the {term!r} half of the "
                    "offline policy. An operator needs both what the switch "
                    "refuses and what it deliberately still allows."
                )


# ─────────────────────── the Rust half of the same sweep ────────────────────
#
# `crates/` was outside the Python scan entirely, which is how two Rust
# downloads (the Kompress model and the fastembed weights) sat unguarded in the
# same PR that guarded the Rust tokenizer for exactly the stated reason. This
# is a text scan, not an AST one: there is no Rust parser here, so "guarded"
# means a guard_egress call earlier in the same `fn` at no deeper indentation.
# Weaker than the Python dominance check, and deliberately so — it is a
# review-time tripwire for a new egress path, and the runtime assertions live
# in each crate's own `#[test]`s.

_RUST_EGRESS_PATTERNS = re.compile(
    r"""
      hf_hub::api::(?:sync|tokio)::Api(?:Builder)?::(?:new|from_env|from_cache)\(
    | (?<![\w:])Api(?:Builder)?::(?:new|from_env|from_cache)\(
    | (?<![\w:])TextEmbedding::try_new\w*\(
    | (?<![\w:])reqwest::(?:Client::(?:new|builder)|get|post)\(
    | (?<![\w:])ureq::(?:agent|builder|get|post|put|delete|request)\(
    """,
    re.VERBOSE,
)

_RUST_FN = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?"
    r"(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?fn\s+\w"
)

_RUST_ALLOWLIST: dict[str, tuple[int, str]] = {
    "headroom-core/src/relevance/embedding.rs": (
        1,
        "cache-only: TextEmbedding::try_new_from_user_defined in load_snapshot "
        "builds the ONNX session from bytes already read off disk and has no "
        "Hub client at all. The files reach the disk through "
        "default_model_repo, whose hf_cache::hub_api is guarded, and only on a cache "
        "miss, so a pre-seeded air-gapped host still loads.",
    ),
    "headroom-proxy/src/proxy.rs": (
        1,
        "user-traffic: the reqwest client the Rust proxy forwards the caller's "
        "own request through, the exact counterpart of the Python proxy's "
        "allowlist entry. An air-gapped deployment points it at an on-prem "
        "endpoint and still needs it to work.",
    ),
}


def _rust_egress_sites() -> dict[str, list[_Site]]:
    """Map ``crates/``-relative path -> egress sites, guarded or not."""
    crates_root = REPO_ROOT / "crates"
    found: dict[str, list[_Site]] = {}
    for path in sorted(crates_root.glob("*/src/**/*.rs")):
        lines = path.read_text(encoding="utf-8").splitlines()
        # Everything from the module-level `#[cfg(test)] mod tests` on is test
        # code: it is expected to build clients, and it never ships. Match the
        # `mod` too — a bare `#[cfg(test)]` also decorates test-only `use`
        # lines near the top of a file, and truncating there would blind the
        # sweep to the entire module (it did, for headroom-proxy/src/proxy.rs).
        for index, line in enumerate(lines):
            if line.rstrip() != "#[cfg(test)]":
                continue
            following = next((nxt for nxt in lines[index + 1 :] if nxt.strip()), "")
            if following.lstrip().startswith("mod "):
                lines = lines[:index]
                break
        sites: list[_Site] = []
        for number, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith(("//", "*", "#[")):
                continue
            match = _RUST_EGRESS_PATTERNS.search(line)
            if not match:
                continue
            start = _enclosing_rust_fn(lines, number)
            if start is None:
                continue
            body = lines[start : number - 1]
            indent = len(line) - len(line.lstrip())
            guarded = any(
                "guard_egress(" in candidate
                and (len(candidate) - len(candidate.lstrip())) <= indent
                for candidate in body
            )
            sites.append(_Site(line=number, text=stripped, callee=match.group(0), guarded=guarded))
        if sites:
            found[path.relative_to(crates_root).as_posix()] = sites
    return found


def _enclosing_rust_fn(lines: list[str], number: int) -> int | None:
    """Index of the line after the `fn` header enclosing line ``number``.

    None when the site is inside a `#[test]`/`#[cfg(test)]` function, which the
    sweep ignores, or when no `fn` header precedes it at all.
    """
    for index in range(number - 1, -1, -1):
        if not _RUST_FN.match(lines[index]):
            continue
        attributes = "\n".join(lines[max(0, index - 5) : index])
        if "#[test]" in attributes or "#[tokio::test]" in attributes:
            return None
        if "#[cfg(test)]" in attributes:
            return None
        return index + 1
    return None


class TestRustEgressChokepointCoverage:
    def test_every_rust_egress_site_is_guarded_or_allowlisted(self) -> None:
        problems: list[str] = []
        unguarded = {
            relpath: [site for site in sites if not site.guarded]
            for relpath, sites in _rust_egress_sites().items()
        }
        unguarded = {relpath: sites for relpath, sites in unguarded.items() if sites}
        for relpath, sites in unguarded.items():
            entry = _RUST_ALLOWLIST.get(relpath)
            if entry is None:
                problems.append(
                    _render(relpath, sites, root="crates")
                    + "\n        (not guarded, not allowlisted)"
                )
                continue
            expected, _reason = entry
            if len(sites) != expected:
                problems.append(
                    _render(relpath, sites, root="crates")
                    + f"\n        (allowlist records {expected}, found {len(sites)})"
                )
        assert not problems, (
            "New or changed outbound egress found in crates/.\n\n"
            + "\n".join(problems)
            + _RESOLUTIONS
        )

    def test_the_guarded_rust_paths_are_seen_as_guarded(self) -> None:
        sites = _rust_egress_sites()
        for relpath in (
            "headroom-core/src/hf_cache.rs",
            "headroom-core/src/relevance/embedding.rs",
        ):
            assert relpath in sites, f"{relpath} has no detected egress site at all"
            # Every site is guarded, except the cache-only loads the allowlist
            # counts for the file (embedding.rs: the user-defined model load).
            unguarded = [site for site in sites[relpath] if not site.guarded]
            assert len(unguarded) < len(sites[relpath]), (
                f"{relpath} has no egress site the Rust sweep sees as guarded"
            )
            assert len(unguarded) == _RUST_ALLOWLIST.get(relpath, (0, ""))[0], (
                f"{relpath} has an egress site the Rust sweep does not see as guarded"
            )

    def test_loaders_that_delegate_egress_name_the_chokepoint(self) -> None:
        """A loader with no client of its own must route through `hf_cache::hub_api`.

        `transforms/kompress.rs` builds no Hub client any more: it calls the
        shared chokepoint, which `hf_cache.rs` guards before constructing
        anything. So it has no egress site for the sweep above to check — and
        the sweep cannot tell "delegates to a guarded helper" apart from "lost
        its only network call by accident".

        This pins the delegation by name, so removing it (or reverting to a
        bare `Api::new()`, which honours neither `HF_ENDPOINT` nor Python's
        cache dir) fails here even though the sweep stays quiet.
        """
        sites = _rust_egress_sites()
        kompress = (REPO_ROOT / "crates" / "headroom-core/src/transforms/kompress.rs").read_text(
            encoding="utf-8"
        )
        assert "headroom-core/src/transforms/kompress.rs" not in sites, (
            "kompress.rs builds its own Hub client again; the egress sweep must "
            "see it, so add it back to the guarded-paths list above"
        )
        assert "hf_cache::hub_api(" in kompress, (
            "kompress.rs neither builds a client nor routes through the guarded "
            "hf_cache::hub_api chokepoint"
        )

    def test_rust_allowlist_has_no_stale_entries(self) -> None:
        unguarded = {
            relpath
            for relpath, sites in _rust_egress_sites().items()
            if any(not site.guarded for site in sites)
        }
        stale = sorted(set(_RUST_ALLOWLIST) - unguarded)
        assert not stale, f"Rust allowlist entries with no unguarded site; delete them: {stale}"
