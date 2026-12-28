"""Keep the proxy the MCode provider points at alive.

``headroom wrap mcode` points the MCode provider at a local proxy, but
that proxy is a foreground process: when the wrap session ends -- or the
machine reboots -- the provider is left pointing at a dead port and every
model call fails.

The keep-alive hook (:mod:`headroom.providers.mcode.hooks`) runs
``headroom init hook ensure --agent mcode` when a session starts. This
module implements that path: it reads the recorded proxy state, and when
the proxy is gone it starts a replacement -- detached, so it outlives the
hook process -- and waits for it to answer.

Three things the replacement has to get right:

* If the port belongs to a managed deployment (a persistent install that
  owns it), that deployment is restarted instead. A standalone proxy on
  the same port would squat it and keep the deployment from binding.
* The replacement runs with the features the original proxy ran with, so
  persistent memory and traffic learning survive a restart.
* A proxy the hook started is recorded with its process id, so
  ``headroom unwrap mcode` can stop it again instead of leaving the port
  occupied.

Everything here is best-effort. The hook runs inside the user's session
start, so every failure path returns ``False`` instead of raising: a
broken keep-alive must never keep the user from working.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from headroom.providers.mcode.config import mcode_data_dir
from headroom.providers.mcode.state import MCodeProxyState, read_mcode_state, write_mcode_state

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


def _managed_profile(port: int) -> str | None:
    """Profile of the managed deployment that owns ``port``, if any."""
    helpers = _live_wrap_module()
    try:
        manifest = helpers._find_persistent_manifest(port)
    except Exception:  # noqa: BLE001 - a broken manifest must not break the hook
        return None
    if manifest is None:
        return None
    profile = getattr(manifest, "profile", None)
    return profile if isinstance(profile, str) and profile else None


def _ensure_managed_profile(profile: str) -> None:
    """Restart a managed deployment, the way its own hook path does."""
    from headroom.cli.init import _ensure_profile_running

    _ensure_profile_running(profile)


def _build_proxy_command(
    port: int,
    upstream: str,
    *,
    memory: bool = False,
    learn: bool = False,
) -> list[str]:
    """Command that starts a proxy on ``port`` forwarding to ``upstream``."""
    from headroom.install.runtime import resolve_headroom_command

    command = [
        *resolve_headroom_command(),
        "proxy",
        "--port",
        str(port),
        "--anthropic-api-url",
        upstream,
    ]
    if memory:
        command.append("--memory")
    if learn:
        command.append("--learn")
    return command


def _spawn_detached_proxy(command: list[str], log_path: Path) -> int:
    """Start ``command`` detached so it outlives the hook process.

    The proxy is spawned in its own session (``start_new_session``) so the
    hook process can exit without taking the proxy down with it. Windows
    gets the equivalent creation flags instead.

    Returns the process id of the started proxy.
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
        process = subprocess.Popen(command, **kwargs)
    finally:
        # The child inherited the descriptor, so the parent's copy is dead
        # weight. Closing it (even when Popen raises) avoids leaking one fd
        # per keep-alive and lets the log file be rotated.
        log_file.close()
    return process.pid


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


def _record_pid(state: MCodeProxyState, pid: int, data_dir: Path | None) -> None:
    """Remember the process id of the proxy the hook started."""
    try:
        write_mcode_state(
            port=state.port,
            upstream=state.upstream,
            provider=state.provider,
            memory=state.memory,
            learn=state.learn,
            pid=pid,
            data_dir=data_dir,
        )
    except OSError as exc:
        logger.warning("could not record the MCode proxy process id: %s", exc)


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
    profile = _managed_profile(state.port)
    if profile is not None:
        # A managed deployment owns this port. Restart that deployment
        # instead: a standalone proxy would squat the port and keep the
        # deployment from binding again.
        _ensure_managed_profile(profile)
        return _wait_for_ready(state.port, timeout_seconds)
    log_path = mcode_data_dir(data_dir) / PROXY_LOG_FILENAME
    command = _build_proxy_command(
        state.port,
        state.upstream,
        memory=state.memory,
        learn=state.learn,
    )
    pid = _spawn_detached_proxy(command, log_path)
    _record_pid(state, pid, data_dir)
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


def _process_command_line(pid: int) -> str:
    """Command line of a running process, or an empty string."""
    if sys.platform.startswith("win"):
        return ""
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def _is_our_proxy_process(pid: int, port: int) -> bool:
    """True when ``pid`` still looks like the proxy it was recorded for.

    The process id was written by the hook that started the proxy, but a
    process id can be reused after that proxy died. The command line has
    to mention Headroom before the process is touched, and the port has to
    still serve a Headroom proxy.
    """
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    command_line = _process_command_line(pid).lower()
    if command_line and "headroom" not in command_line:
        return False
    return _is_headroom_proxy(port)


def stop_mcode_proxy(data_dir: Path | None = None) -> bool:
    """Stop the proxy the keep-alive hook started.

    Returns ``True`` when a proxy was stopped. A proxy the user started
    themselves is left running: only the one the hook spawned is recorded,
    and only that one is stopped.
    """
    state = read_mcode_state(data_dir)
    if state is None or state.pid is None:
        return False
    if not _is_our_proxy_process(state.pid, state.port):
        return False
    try:
        os.kill(state.pid, signal.SIGTERM)
    except OSError as exc:
        logger.warning("could not stop the MCode proxy: %s", exc)
        return False
    return True
