"""Deployment presets: one setting, ``HEADROOM_PRESET``, for a deployment type.

A preset fills in a few environment variables before the proxy reads its
configuration. Anything the operator set (environment, settings.json, CLI flag)
wins, except under ``provider-zdr``: there a value that would keep request
content longer than a provider's "No content" retention tier allows is refused.
``gateway-stateless`` refuses any shared store while stateless mode is on, as
startup does, and a shared session store while CCR stays on one replica.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, MutableMapping

from headroom.exceptions import ConfigurationError
from headroom.paths import environ_is_stateless, stateless_env_enabled

logger = logging.getLogger(__name__)

PRESET_ENV = "HEADROOM_PRESET"
# Variables the preset itself set. A re-exec'd proxy or a uvicorn worker
# inherits them, and must still report them as preset values, not overrides.
_SET_BY_PRESET_ENV = "_HEADROOM_PRESET_SET"

# Kompress inside requests stalls 3-15 s on a CPU. Condensing tool and skill
# descriptions loads its own model and does not read this variable.
_NO_IN_REQUEST_KOMPRESS = {"HEADROOM_DISABLE_KOMPRESS": "1"}
_STATELESS = {
    # No shared store: HEADROOM_STATE=no_content refuses one. A gateway that
    # runs a shared Redis uses the provider preset instead.
    "HEADROOM_STATELESS": "1",
    "HEADROOM_CCR_BACKEND": "memory",
    "ROUTEMEGOOD_PERSIST": "0",
    # Read by builds that know HEADROOM_STATE; ignored by older ones.
    "HEADROOM_STATE": "no_content",
    # Recompute the frozen prefix from each request, so replicas and restarts
    # send the same bytes without a shared store. The replay memo keeps its
    # default: no_content allows content in process memory.
    "HEADROOM_PREFIX_MODE": "replay",
}

PRESETS: dict[str, dict[str, str]] = {
    "laptop": {},
    "provider": dict(_NO_IN_REQUEST_KOMPRESS),
    "gateway-stateless": {**_NO_IN_REQUEST_KOMPRESS, **_STATELESS},
    "provider-zdr": {
        **_NO_IN_REQUEST_KOMPRESS,
        **_STATELESS,
        "HEADROOM_TELEMETRY": "off",
        "HEADROOM_BEACON": "off",
        # The Kiro extension treats an empty value as "do not record".
        "HEADROOM_KIRO_TOOL_CAPTURE": "",
        "HEADROOM_KIRO_TURNLOG": "",
    },
}

_ZDR = "provider-zdr"
_TRUE = ("1", "true", "yes", "on")
# provider-zdr refuses these values: each keeps request content somewhere
# that outlives the request (Redis, disk, logs) or sends data out.
_ZDR_LOOSENING: dict[str, Callable[[str], bool]] = {
    "HEADROOM_CCR_BACKEND": lambda v: v not in ("", "memory"),
    "HEADROOM_COMPRESS_SESSION_STORE": lambda v: v != "",
    "HEADROOM_LOG_MESSAGES": lambda v: v in _TRUE,
    "HEADROOM_CODEX_WIRE_DEBUG": lambda v: v in _TRUE,
    "HEADROOM_LOG_PAYLOAD_PREVIEW": lambda v: v in _TRUE,
    # Each writes request content to disk: compression probe recordings,
    # whole-conversation dumps on a prefix mismatch, and prefix-tracker state
    # saved at shutdown. Their readers strip the value, so blank means off.
    "HEADROOM_PROBE_RECORD_DIR": lambda v: v != "",
    "HEADROOM_DEBUG_PREFIX_MISMATCH": lambda v: v != "",
    "HEADROOM_PREFIX_STATE_FILE": lambda v: v != "",
    # full/all/content puts request content into logs (headroom/log_safety.py).
    "HEADROOM_DEBUG_DUMP": lambda v: v in ("full", "all", "content"),
    "HEADROOM_STATELESS": lambda v: not stateless_env_enabled(v),
    "HEADROOM_STATE": lambda v: v not in ("no_content", "none"),
    "HEADROOM_TELEMETRY": lambda v: v in (*_TRUE, "enable", "enabled"),
    "HEADROOM_BEACON": lambda v: v in (*_TRUE, "enable", "enabled"),
}


def active_preset(environ: Mapping[str, str] = os.environ) -> str | None:
    """Return the preset named by ``HEADROOM_PRESET``, or None when unset.

    Raises ConfigurationError for a name that is not a preset.
    """
    name = environ.get(PRESET_ENV, "").strip().lower()
    if not name:
        return None
    if name not in PRESETS:
        raise ConfigurationError(
            f"{PRESET_ENV}={name!r} is not a preset; use one of {', '.join(PRESETS)}."
        )
    return name


def _set_by_preset(environ: Mapping[str, str]) -> set[str]:
    return {v for v in environ.get(_SET_BY_PRESET_ENV, "").split(",") if v}


def preset_set_env_keys(environ: Mapping[str, str] = os.environ) -> frozenset[str]:
    """Variables the preset set, which are preset values rather than operator exports."""
    return frozenset(_set_by_preset(environ))


def apply_preset(environ: MutableMapping[str, str] = os.environ) -> str | None:
    """Fill in the active preset's variables that are not already set, then validate.

    Returns the preset name (None when no preset is set). Raises
    ConfigurationError for an unknown preset or for a value the preset refuses
    (see :func:`refuse_loosening`).
    """
    name = fill_preset(environ)
    if name is not None:
        refuse_loosening(environ)
    return name


def fill_preset(environ: MutableMapping[str, str] = os.environ) -> str | None:
    """Fill in the active preset's variables that are not already set, without validating.

    For a caller that resolves its own flags afterwards (the proxy CLI) and
    must validate the resolved values with :func:`refuse_loosening` before
    starting. Raises ConfigurationError only for an unknown preset.
    """
    name = active_preset(environ)
    if name is None:
        return None
    values = PRESETS[name]
    newly_set = {var for var in values if var not in environ}
    for var in newly_set:
        environ[var] = values[var]
    set_by_preset = _set_by_preset(environ) | newly_set
    if set_by_preset:
        environ[_SET_BY_PRESET_ENV] = ",".join(sorted(set_by_preset))
    return name


def refuse_loosening(environ: Mapping[str, str]) -> None:
    """Raise ConfigurationError for a value the active preset cannot honour.

    Under ``provider-zdr``: any value that loosens retention. Under
    ``gateway-stateless``: any shared store while stateless mode is on (the
    startup guard refuses it), else a shared session store with replica-local CCR.
    """
    name = active_preset(environ)
    if name == "gateway-stateless":
        _refuse_shared_sessions_with_local_ccr(environ)
    if name != _ZDR:
        return
    for var, loosens in _ZDR_LOOSENING.items():
        if var in environ and loosens(environ[var].strip().lower()):
            # The value is never echoed: a store URL can carry a password.
            raise ConfigurationError(
                f"{var} is set to a value that keeps request content longer than "
                f"{PRESET_ENV}={_ZDR} allows; unset {var} (environment or settings.json) "
                "or choose another preset."
            )


def _refuse_shared_sessions_with_local_ccr(environ: Mapping[str, str]) -> None:
    # The preset turns stateless mode on, and startup then refuses every shared
    # store; judge the same effective values here so preset and doctor agree.
    # The preset's HEADROOM_STATE=no_content implies stateless mode on its own.
    if environ_is_stateless(environ):
        from headroom.cache.compression_store import refuse_shared_store_when_stateless

        try:
            refuse_shared_store_when_stateless(True, environ)
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"{exc} {PRESET_ENV}=gateway-stateless runs stateless; for a gateway with "
                f"a shared Redis use {PRESET_ENV}=provider."
            ) from exc
        return
    # Stateless mode turned off (HEADROOM_STATELESS=0 and HEADROOM_STATE=full): replicas would share transcripts whose CCR
    # markers resolve only on the replica that wrote them
    # (headroom/cache/shared_sessions.py).
    # Unset CCR follows the session store to Redis; memory and SQLite (a file
    # on one host, and memory again in stateless mode) stay on this replica.
    store = environ.get("HEADROOM_COMPRESS_SESSION_STORE", "").strip()
    ccr = environ.get("HEADROOM_CCR_BACKEND", "").strip().lower()
    if store and ccr in ("memory", "sqlite"):
        raise ConfigurationError(
            f"HEADROOM_COMPRESS_SESSION_STORE is set, but {PRESET_ENV}=gateway-stateless "
            f"keeps tool output (HEADROOM_CCR_BACKEND={ccr}) on one replica, so another "
            "replica could not retrieve it. For a gateway with a shared Redis use "
            f"{PRESET_ENV}=provider; otherwise unset HEADROOM_COMPRESS_SESSION_STORE "
            "(environment or settings.json)."
        )


def preset_sources(environ: Mapping[str, str] = os.environ) -> list[tuple[str, str, str]]:
    """(variable, effective value, source) for every preset-owned variable.

    Source is ``preset`` (the active preset set it), ``environment`` (the
    operator set it) or ``default`` (unset; Headroom's built-in default).
    """
    values = PRESETS.get(environ.get(PRESET_ENV, "").strip().lower(), {})
    set_by_preset = _set_by_preset(environ)
    rows = []
    for var in sorted({var for preset in PRESETS.values() for var in preset}):
        if var in environ and var not in set_by_preset:
            rows.append((var, environ[var], "environment"))
        elif var in values:
            rows.append((var, values[var], "preset"))
        else:
            rows.append((var, "(unset)", "default"))
    return rows


def log_active_preset(environ: Mapping[str, str] = os.environ) -> None:
    """Log the active preset, what it set and what the operator overrode."""
    name = active_preset(environ)
    if name is None:
        return
    values = PRESETS[name]
    rows = [row for row in preset_sources(environ) if row[0] in values]
    set_here = [f"{var}={value}" for var, value, source in rows if source == "preset"]
    overridden = [f"{var}={value}" for var, value, source in rows if source == "environment"]
    logger.info(
        "Preset %s: set %s; overridden by environment: %s",
        name,
        ", ".join(set_here) or "nothing",
        ", ".join(overridden) or "nothing",
    )
