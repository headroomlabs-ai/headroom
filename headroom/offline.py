"""Air-gap / no-egress master switch (``HEADROOM_OFFLINE``).

THE POLICY, in one sentence: with ``HEADROOM_OFFLINE`` set, Headroom refuses
every connection **Headroom itself decides to make to a destination Headroom
itself chose**, and keeps working for the two kinds of traffic an air-gapped
deployment exists to carry.

Refused (this is not a sample — it is the rule, and the meta-test enforces it):
the telemetry beacon, the update check, the license/usage reporter, OTLP and
Langfuse export, HuggingFace/Kompress/fastembed model downloads, tiktoken
vocabulary downloads (a cached vocabulary still loads; litellm repoints
``TIKTOKEN_CACHE_DIR`` on import, see docs/content/docs/security-model.mdx), release-binary
downloads (codebase-memory-mcp among them), litellm's import-time pricing-table
refresh, CrewAI's import-time install tracking, eval dataset downloads and the
provider SDK clients the eval harness drives, GitHub Copilot device-flow auth and token
exchange, the Anthropic / Codex / Copilot subscription pollers, Bedrock
inference-profile discovery, the OpenAI embedders, both Headroom Cloud
compression integrations, and the TLS
diagnostics (``doctor --network`` endpoint checks and the certificate-chain
re-probe after an upstream TLS failure).

Permitted, explicitly and by name — an air-gapped deployment needs these and
none of them is Headroom phoning home:

``user-traffic``
    The proxy forwarding the caller's own request to the upstream the operator
    configured. Forwarding a request the user's client made, to the endpoint
    the user pointed Headroom at, is the proxy's entire job. An air-gapped
    install points it at an on-prem model endpoint.
``operator-endpoint``
    Headroom dialling an address that comes **entirely** from operator
    configuration and whose default is loopback — today that is exactly one
    thing, the Ollama embedder (``http://localhost:11434``). No hard-coded
    internet host may hide behind this category.
``loopback``
    Hard-coded ``127.0.0.1`` traffic to the operator's own local proxy: the
    readiness and health probes, ``headroom doctor``, the MCP sidecar.
``gated``
    A path that an ``is_offline()`` check upstream already makes unreachable,
    so the connection is never even built.

Those four are the complete list of exceptions. There is no "known violation"
category: a path that dials out under ``HEADROOM_OFFLINE`` for any other
reason is a bug, not an entry in a table.

:func:`guard_egress` is the chokepoint: a path that is about to open an
outbound connection calls it and gets a loud :class:`OfflineEgressBlocked`
instead of a socket. Prefer it over a bare ``if is_offline(): return`` at any
call site that actually dials out — the meta-test in
``tests/test_offline_egress_chokepoint.py`` enumerates the outbound clients in
``headroom/`` and ``crates/`` and requires each **site** to have a guard that
dominates it or to be counted in an allowlist under one of the four categories
above, so the guard is what keeps a newly-added egress path from silently
escaping the air-gap.

A refusal must reach a human as a sentence, never as a traceback and never as
a silent degradation. Interactive paths get that from the CLI boundary in
``headroom/cli/main.py``, which turns the refusal into a Click error; model
loaders translate it into their own "model unavailable"; background pollers
call :func:`note_refusal` and stop.

Kept at the top level (depends only on the stdlib) so any layer — telemetry,
proxy, model code — can import it without creating a package cycle.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

# Whitespace trimmed off the raw value before matching. Enumerated rather than
# left to ``str.strip()``'s default, because that default is Python's
# ``str.isspace()`` — which includes U+001C-U+001F (the ASCII file/group/record
# /unit separators) — while Rust's ``str::trim()`` is the Unicode White_Space
# property, which does not. ``HEADROOM_OFFLINE=$'\x1c1'`` therefore read as
# offline to Python and online to Rust: one process air-gapped, the other not,
# from one environment variable. Neither side's default is more right than the
# other, so both now trim exactly this set. Mirrored by ``TRIM_CHARS`` in
# ``crates/headroom-core/src/offline.rs``; the parity test compares them.
#
# Case folding needs no such treatment: Python's ``str.lower()`` and Rust's
# ``to_ascii_lowercase()`` differ only on non-ASCII input, and no non-ASCII
# character lowercases into any character of "1"/"true"/"yes"/"on".
_TRIM_CHARS = " \t\n\r\x0b\x0c"

OFFLINE_ENV = "HEADROOM_OFFLINE"


def is_offline() -> bool:
    """Return True when ``HEADROOM_OFFLINE`` selects fully-offline operation."""
    return os.environ.get(OFFLINE_ENV, "").strip(_TRIM_CHARS).lower() in _TRUE_VALUES


def apply_offline_env() -> None:
    """Force HuggingFace/Transformers offline so model code uses only locally
    cached artifacts and never reaches the Hub.

    Idempotent and uses ``setdefault`` so an explicit operator override (e.g.
    ``HF_HUB_OFFLINE=0``) still wins. Call once early in startup.
    """
    if is_offline():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        pin_hf_hub_telemetry_off()


class _OfflineEnvPin:
    """An environment variable Headroom forces while ``HEADROOM_OFFLINE`` is
    on, for a third-party library that dials out during its own import and
    only listens to that variable.

    Overwritten rather than ``setdefault``: these libraries accept only
    ``true``, so an operator ``1``, ``False`` or empty value would reopen a
    connection the air-gap switch exists to refuse. The pin is Headroom's, so
    it is also undone: called with the switch off, it puts back the value it
    replaced, provided the variable still holds the pin. An operator's own
    value is never touched outside offline mode.
    """

    def __init__(self, name: str, value: str) -> None:
        self.name = name
        self.value = value
        # Unset while no pin is in place; otherwise a 1-tuple of the value the
        # pin replaced (None when the variable was absent).
        self.before: tuple[str | None] | None = None

    def __call__(self) -> None:
        if is_offline():
            if self.before is None:
                self.before = (os.environ.get(self.name),)
            os.environ[self.name] = self.value
        elif self.before is not None:
            (before,) = self.before
            self.before = None
            if os.environ.get(self.name) == self.value:
                if before is None:
                    os.environ.pop(self.name, None)
                else:
                    os.environ[self.name] = before


_hf_telemetry_pin = _OfflineEnvPin("HF_HUB_DISABLE_TELEMETRY", "1")


def pin_hf_hub_telemetry_off() -> None:
    """Under ``HEADROOM_OFFLINE``, stop huggingface_hub from dialling out.

    huggingface_hub>=2 builds request headers even for a cache-only lookup, and
    doing so refreshes its agent-harness registry over the network unless
    telemetry is off. The environment variable covers a Hub not yet imported;
    the constant, read at call time, covers one that already is.
    """
    _hf_telemetry_pin()
    constants: Any = sys.modules.get("huggingface_hub.constants")
    if constants is not None and is_offline():
        constants.HF_HUB_DISABLE_TELEMETRY = True


_hf_cache_only_active: ContextVar[bool] = ContextVar("headroom_hf_cache_only", default=False)


@contextmanager
def hf_cache_only() -> Iterator[None]:
    """Keep a cache-only huggingface_hub lookup off the network, online too.

    Hub builds request headers before it honours ``local_files_only``, and that
    refreshes its agent-harness registry over the network. Inside this block,
    in this thread only, agent detection is skipped. Telemetry stays as the
    operator set it everywhere else.
    """
    try:
        from huggingface_hub.utils import _headers
    except ImportError:
        yield
        return
    headers: Any = _headers
    detect = getattr(headers, "detect_agent", None)  # absent before Hub 2.x
    if detect is not None and not getattr(detect, "_headroom_wrapped", False):

        def detect_unless_cache_only() -> str | None:
            return None if _hf_cache_only_active.get() else detect()

        detect_unless_cache_only._headroom_wrapped = True  # type: ignore[attr-defined]
        headers.detect_agent = detect_unless_cache_only
    token = _hf_cache_only_active.set(True)
    try:
        yield
    finally:
        _hf_cache_only_active.reset(token)


LITELLM_LOCAL_COST_MAP_ENV = "LITELLM_LOCAL_MODEL_COST_MAP"
_litellm_cost_map_pin = _OfflineEnvPin(LITELLM_LOCAL_COST_MAP_ENV, "True")

CREWAI_TELEMETRY_ENV = "CREWAI_DISABLE_TELEMETRY"
_crewai_telemetry_pin = _OfflineEnvPin(CREWAI_TELEMETRY_ENV, "true")


def pin_litellm_cost_map_local() -> None:
    """Keep litellm on its bundled pricing table under ``HEADROOM_OFFLINE``.

    ``import litellm`` fetches ``model_prices_and_context_window.json`` from
    raw.githubusercontent.com at import time (three attempts) unless
    ``LITELLM_LOCAL_MODEL_COST_MAP`` is ``true``. That is not a client Headroom
    builds, so no ``guard_egress`` site can dominate it; the only lever is the
    env var, read once during that import. So every ``import litellm`` in
    ``headroom/`` calls this first, in the same scope, because the switch is
    read when it is checked rather than when the package loads
    (``create_app(ProxyConfig(offline=True))`` turns it on after import). The
    chokepoint meta-test fails the build for an import that does not.
    ``headroom/__init__.py`` also calls it, which covers a host process that
    imports litellm itself after importing Headroom; a host that imports
    litellm *before* Headroom has made that fetch already and must set the
    variable itself.

    Forced and given back as described on :class:`_OfflineEnvPin`, so a
    process that leaves offline mode before its first litellm import gets the
    online pricing refresh again.
    """
    _litellm_cost_map_pin()


def pin_crewai_telemetry_off() -> None:
    """Keep CrewAI's install tracking quiet under ``HEADROOM_OFFLINE``.

    ``import crewai`` starts a thread that requests a Scarf pixel from
    api.scarf.sh unless ``CREWAI_DISABLE_TELEMETRY`` (or ``OTEL_SDK_DISABLED``
    / ``CREWAI_DISABLE_TRACKING``) is ``true``. Headroom imports CrewAI
    whenever it is installed, through ``headroom.integrations``, so even a
    LiteLLM callback import under the air-gap switch dialled out. As with
    litellm, the variable is the only lever, so every ``crewai`` import in
    ``headroom/`` calls this first (the chokepoint meta-test enforces it), and
    it is forced and given back as described on :class:`_OfflineEnvPin`.
    """
    _crewai_telemetry_pin()


class OfflineEgressBlocked(BaseException):
    """Raised by :func:`guard_egress` when ``HEADROOM_OFFLINE`` is in force.

    A distinct, named type so callers can tell "the operator air-gapped this
    box" apart from "the network was flaky". That distinction matters because
    several Headroom egress paths deliberately fail OPEN on network errors
    (remote Kompress passes content through verbatim, the license reporter
    falls back to a cached grant). Fail-open is right for a flaky endpoint and
    WRONG for a policy refusal: swallowing this turns the air-gap switch back
    into a suggestion.

    **It derives from BaseException, not Exception, on purpose.** The first
    version of this class was a ``RuntimeError`` whose docstring asked every
    broad handler to re-raise it. Nothing did — there were zero re-raise sites
    in the package — and the refusal was swallowed by four reachable
    ``except Exception`` blocks on the way out of a single ``/v1/messages``
    request, which returned 200 with the content uncompressed while the guard
    had fired twice. A convention that has to be re-applied at every future
    ``except Exception`` in a 100k-line codebase is not a guarantee; the type
    hierarchy is. This is the same reason ``KeyboardInterrupt`` and
    ``SystemExit`` sit outside ``Exception``: a policy decision is control
    flow, not a runtime error to degrade around.

    Consequences to know about:

    * ``except Exception`` no longer catches it anywhere — including in
      third-party code (httpx, the OTEL SDK, Starlette's error middleware).
    * ``except BaseException`` still does. Those are rare, they are enumerated
      by ``tests/test_offline_egress_chokepoint.py``'s broad-handler sweep, and
      each must either re-raise or carry a written reason.
    * Reaching this at request time means the operator changed the environment
      under a running proxy; the ordinary contradictory-configuration case is
      caught at startup by ``headroom/proxy/server.py``'s offline preflight,
      which exits 78 with an explanation instead.
    * Where a refusal SHOULD become a degradation, the boundary that owns the
      degradation says so explicitly. Fetching public model weights is not data
      leaving the box, so each optional model loader catches this and re-raises
      its own "model unavailable" error with the switch named — see
      ``kompress_compressor._hf_artifact``, ``image/onnx_router._hf_artifact``
      and the ONNX embedder in ``memory/adapters/embedders.py``. Translating is
      fine; inheriting a translation from whichever ``except Exception`` happens
      to be in the stack is what this type prevents.
    """

    def __init__(self, purpose: str, destination: str | None = None) -> None:
        self.purpose = purpose
        self.destination = destination
        where = f" to {destination}" if destination else ""
        super().__init__(
            f"{OFFLINE_ENV} is set: refusing outbound network access for "
            f"{purpose}{where}. Unset {OFFLINE_ENV}, or turn off the feature "
            f"that needs this connection."
        )


def guard_egress(purpose: str, destination: str | None = None) -> None:
    """The single chokepoint every Headroom-initiated egress path must call.

    Raise :class:`OfflineEgressBlocked` when ``HEADROOM_OFFLINE`` selects
    offline operation; return silently otherwise.

    Call it BEFORE the socket exists — before constructing the client, not
    just before the request — so a pooled/keep-alive connection is never even
    opened. ``purpose`` and ``destination`` land verbatim in the message, so
    an operator who trips this learns which feature to turn off.

    Why raise instead of returning a no-op result: a silent skip is
    indistinguishable from success at the call site, so a future refactor can
    quietly reintroduce egress and nothing fails. A loud, named exception is
    what makes the meta-test in ``tests/test_offline_egress_chokepoint.py``
    able to assert "every egress path is behind this or allowlisted".

    Deliberately NOT exempted:

    * Loopback / in-cluster destinations. The guard cannot reliably tell an
      in-cluster collector from an internet host (DNS, proxies and sidecars
      all blur it), and ``HEADROOM_OFFLINE`` is documented as "no outbound
      traffic". Paths that only ever talk to ``127.0.0.1`` — the readiness
      probes, the proxy's own ``/livez`` check — simply do not call the guard
      and are allowlisted by name in the meta-test instead.
    * The proxy's own request forwarding to the caller's configured upstream.
      That is the caller's traffic, not Headroom phoning home; an air-gapped
      deployment points it at an on-prem endpoint and still needs it to work.
    """
    if is_offline():
        raise OfflineEgressBlocked(purpose, destination)


# Purposes already reported, so a poller that runs every 30s says it once at
# WARNING and then keeps quiet. Module-level rather than per-object because
# several of these pollers are recreated per poll.
_REPORTED_REFUSALS: set[str] = set()


def note_refusal(blocked: OfflineEgressBlocked, log: logging.Logger) -> str:
    """Report an air-gap refusal on a background path and return its message.

    Background pollers and other fire-and-forget tasks cannot let a
    ``BaseException`` escape — an unhandled task exception is a traceback in
    the log, not an explanation, and asyncio may not surface it until the
    task is garbage collected. They also must not swallow the refusal
    silently, because "the subscription window stopped updating" with no
    stated cause is the exact confusion this switch was supposed to end.

    So: catch :class:`OfflineEgressBlocked` specifically, call this, and stop.
    The first refusal for a given purpose is logged at WARNING with the switch
    named; later ones drop to DEBUG so a 30-second poller does not flood the
    log with a decision the operator already made.
    """
    message = str(blocked)
    if blocked.purpose in _REPORTED_REFUSALS:
        log.debug("%s", message)
    else:
        _REPORTED_REFUSALS.add(blocked.purpose)
        log.warning("%s", message)
    return message
