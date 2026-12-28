"""Keep the proxy the MCode provider points at alive.

``headroom wrap mcode`` points the MCode provider at a local proxy, but
that proxy is a foreground process: when the wrap session ends -- or the
machine reboots -- the provider is left pointing at a dead port and every
model call fails.

The keep-alive hook (:mod:`headroom.providers.mcode.hooks`) runs
``headroom init hook ensure --agent mcode`` when a session starts. This
module implements that path: it reads the recorded proxy state, and when
the proxy is gone it starts a replacement -- detached, so it outlives the
hook process -- and waits for it to answer.

Everything here is best-effort. The hook runs inside the user's session
start, so every failure path returns ``False`` instead of raising: a
broken keep-alive must never keep the user from working.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from headroom.providers.mcode.config import mcode_data_dir
from headroom.providers.mcode.state import read_mcode_state

logger = logging.getLogger(__name__)

# Log file the detached proxy writes to, next to the recorded proxy state.
PROXY_LOG_FILENAME = "headroom-mcode-proxy.log"

# Seconds between readiness probes while the proxy starts.
POLL_INTERVAL_SECONDS = 0.25

# `service` value a Headroom proxy reports on `/health`.
HEADROOM_PROXY_SERVICE = "headroom-proxy"


def _live_wrap_module() -> Any:
    """Return the live ``headroom.cli.wrap`` module.

    Imported lazily on purpose: ``headroom.cli.wrap`` imports the MCode
    provider package at module import time, so a module-level import here
    would close an import cycle.
    """
    from headroom.cli import wrap

    return wrap


def _proxy_health(port: int) -> dict[str, Any] | None:
    """Return the ``/health`` payload of the proxy on ``port``."""
    helpers = _live_wrap_module()
    payload = helpers._query_proxy_health(port)
    return payload if isinstance(payload, dict) else None


def _is_headroom_proxy(port: int) -> bool:
    """True when a Headroom proxy answers on ``port``.

    The ``service`` field is the identity marker: ``headroom-proxy``
    means the listener is Headroom's own, anything else is a foreign
    service that must never receive the user's API key.
    """
    payload = _proxy_health(port)
    return payload is not None and payload.get("service") == HEADROOM_PROXY_SERVICE


def _port_has_listener(port: int) -> bool:
    """True when something accepts TCP connections on ``port``."""
    helpers = _live_wrap_module()
    return bool(helpers._check_proxy(port))


def _build_proxy_command(port: int, upstream: str) -> list[str]:
    """Command that starts a proxy on ``port`` forwarding to ``upstream``."""
    from headroom.install.runtime import resolve_headroom_command

    return [
        *resolve_headroom_command(),
        "proxy",
        "--port",
        str(port),
        "--anthropic-api-url",
        upstream,
    ]


def _spawn_detached_proxy(command: list[str], log_path: Path) -> None:
    """Start ``command`` detached so it outlives the hook process.

    The proxy is spawned in its own session (``start_new_session``) so the
    hook process can exit without taking the proxy down with it. Windows
    gets the equivalent creation flags instead.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "a", encoding="utf-8", errors="replace")  # noqa: SIM115
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_file,
        "stderr": log_file,
    }
    if sys.platform.startswith("win"):
        # DETACHED_PROCESS makes CREATE_NO_WINDOW a no-op (per Win32 docs), so
        # a detached console child pops up a visible window; CREATE_NO_WINDOW
        # still detaches the child from the parent's console.
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(command, **kwargs)
    finally:
        # The child inherited the descriptor, so the parent's copy is dead
        # weight. Closing it (even when Popen raises) avoids leaking one fd
        # per keep-alive and lets the log file be rotated.
        log_file.close()


def _wait_for_ready(port: int, timeout_seconds: float) -> bool:
    """Poll ``port`` until a Headroom proxy answers or the timeout passes."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        if _is_headroom_proxy(port):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(POLL_INTERVAL_SECONDS, remaining))


def _ensure_proxy(data_dir: Path | None, *, timeout_seconds: float) -> bool:
    """Body of :func:`ensure_mcode_proxy`, without the safety net."""
    state = read_mcode_state(data_dir)
    if state is None:
        # Nothing was wrapped: there is no proxy to keep alive.
        return False
    if not 1 <= state.port <= 65535:
        logger.warning("recorded MCode proxy port %s is not a valid port", state.port)
        return False
    if _is_headroom_proxy(state.port):
        return True
    if _port_has_listener(state.port):
        # The port belongs to something else. Pointing MCode at it would
        # hand the user's API key to that listener, so leave it alone.
        logger.warning(
            "port %s is taken by a service that is not a Headroom proxy; "
            "not starting one and leaving the MCode provider alone",
            state.port,
        )
        return False
    log_path = mcode_data_dir(data_dir) / PROXY_LOG_FILENAME
    _spawn_detached_proxy(_build_proxy_command(state.port, state.upstream), log_path)
    return _wait_for_ready(state.port, timeout_seconds)


def ensure_mcode_proxy(data_dir: Path | None = None, *, timeout_seconds: float = 8.0) -> bool:
    """Make sure the proxy the MCode provider points at is alive.

    Returns ``True`` when a Headroom proxy answers on the recorded port
    once the function returns, ``False`` otherwise. The function never
    raises: it runs from a session-start hook, where a crash would keep
    the user from working.
    """
    try:
        return _ensure_proxy(data_dir, timeout_seconds=timeout_seconds)
    except Exception as exc:  # noqa: BLE001 - a hook must never break the session
        logger.warning("could not keep the MCode proxy alive: %s", exc)
        return False
