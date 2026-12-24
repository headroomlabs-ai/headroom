"""#5328: deprecated env var aliases HEADROOM_STATELESS and HEADROOM_BEACON.

``HEADROOM_STATELESS=1`` is read as ``HEADROOM_STATE=no_content`` (with a
one-time deprecation warning) and ``HEADROOM_BEACON=off`` is read as
``HEADROOM_TELEMETRY=off`` (with a one-time deprecation warning). Explicit
canonical variables win when both are set, and preset-injected values stay quiet.
"""

from __future__ import annotations

import logging

import pytest

from headroom import paths, presets
from headroom.exceptions import ConfigurationError
from headroom.telemetry import beacon


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def env_logs():
    paths._reset_deprecation_notices()
    beacon._reset_deprecation_notices()
    handlers = []
    for name in ("headroom.paths", "headroom.telemetry.beacon"):
        lg = logging.getLogger(name)
        h = _Capture()
        lg.addHandler(h)
        handlers.append((lg, h))
    try:
        yield handlers[0][1], handlers[1][1]
    finally:
        for lg, h in handlers:
            lg.removeHandler(h)
        paths._reset_deprecation_notices()
        beacon._reset_deprecation_notices()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        "HEADROOM_STATE",
        "HEADROOM_STATELESS",
        "HEADROOM_BEACON",
        "HEADROOM_TELEMETRY",
        "HEADROOM_OFFLINE",
        "DO_NOT_TRACK",
        "HEADROOM_PRESET",
        "_HEADROOM_PRESET_SET",
    ):
        monkeypatch.delenv(var, raising=False)
    paths.set_process_stateless(False)
    yield
    paths.set_process_stateless(False)


# --- HEADROOM_STATELESS -> HEADROOM_STATE=no_content ---------------------


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_stateless_reads_as_state_no_content_and_warns_once(monkeypatch, env_logs, value):
    paths_log, _ = env_logs
    monkeypatch.setenv("HEADROOM_STATELESS", value)

    assert paths.state_level() == "no_content"
    assert paths.state_level() == "no_content"  # second call does not re-warn
    assert paths.process_is_stateless() is True
    assert paths.retains_content() is True
    assert paths.logs_content() is False

    warnings = [m for m in paths_log.messages if "state_env_deprecated" in m]
    assert len(warnings) == 1
    assert "HEADROOM_STATELESS" in warnings[0]
    assert "HEADROOM_STATE=no_content" in warnings[0]


def test_stateless_zero_reads_as_state_full_with_deprecation_warning(monkeypatch, env_logs):
    paths_log, _ = env_logs
    monkeypatch.setenv("HEADROOM_STATELESS", "0")

    assert paths.state_level() == "full"
    assert paths.process_is_stateless() is False
    assert paths.logs_content() is True
    assert any("state_env_deprecated" in m for m in paths_log.messages)


def test_canonical_state_wins_over_deprecated_stateless(monkeypatch, env_logs):
    paths_log, _ = env_logs
    monkeypatch.setenv("HEADROOM_STATE", "full")
    monkeypatch.setenv("HEADROOM_STATELESS", "1")

    assert paths.state_level() == "full"
    assert paths.process_is_stateless() is False
    assert paths.logs_content() is True
    assert any("state_env_conflict" in m for m in paths_log.messages)


def test_state_none_wins_quietly_over_stateless_one(monkeypatch, env_logs):
    paths_log, _ = env_logs
    monkeypatch.setenv("HEADROOM_STATE", "none")
    monkeypatch.setenv("HEADROOM_STATELESS", "1")

    assert paths.state_level() == "none"
    assert paths.retains_content() is False
    assert paths.logs_content() is False
    assert paths_log.messages == []


def test_preset_injected_stateless_does_not_warn(monkeypatch, env_logs):
    paths_log, _ = env_logs
    monkeypatch.setenv("HEADROOM_PRESET", "gateway-stateless")
    presets.apply_preset()

    assert paths.state_level() == "no_content"
    assert paths_log.messages == []


def test_stateless_enforces_no_content_guards_in_proxy(monkeypatch):
    pytest.importorskip("fastapi")
    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setenv("HEADROOM_STATELESS", "1")
    monkeypatch.setenv("HEADROOM_CODEX_WIRE_DEBUG", "1")

    with pytest.raises(ConfigurationError, match="HEADROOM_CODEX_WIRE_DEBUG"):
        create_app(ProxyConfig(mode="token", rate_limit_enabled=False, cost_tracking_enabled=False))


# --- HEADROOM_BEACON -> HEADROOM_TELEMETRY -------------------------------


@pytest.mark.parametrize("value", ["off", "false", "0", "no", "disable", "disabled"])
def test_beacon_off_reads_as_telemetry_off_and_warns_once(monkeypatch, env_logs, value):
    _, beacon_log = env_logs
    monkeypatch.setenv("HEADROOM_BEACON", value)

    assert beacon.is_beacon_enabled() is False
    assert beacon.is_telemetry_enabled() is False
    assert beacon.beacon_off_reason() == f"HEADROOM_BEACON={value}"
    # Repeat calls do not duplicate the deprecation warning.
    assert beacon.is_beacon_enabled() is False

    warnings = [m for m in beacon_log.messages if "telemetry_env_deprecated" in m]
    assert len(warnings) == 1
    assert "HEADROOM_BEACON" in warnings[0]
    assert "HEADROOM_TELEMETRY" in warnings[0]


def test_beacon_off_with_explicit_telemetry_off_is_quiet(monkeypatch, env_logs):
    _, beacon_log = env_logs
    monkeypatch.setenv("HEADROOM_TELEMETRY", "off")
    monkeypatch.setenv("HEADROOM_BEACON", "off")

    assert beacon.is_beacon_enabled() is False
    assert beacon.is_telemetry_enabled() is False
    assert beacon_log.messages == []


def test_preset_injected_beacon_off_does_not_warn(monkeypatch, env_logs):
    _, beacon_log = env_logs
    monkeypatch.setenv("HEADROOM_PRESET", "provider-zdr")
    presets.apply_preset()

    assert beacon.is_beacon_enabled() is False
    assert beacon.is_telemetry_enabled() is False
    assert beacon_log.messages == []


def test_provider_zdr_refuses_beacon_on():
    with pytest.raises(ConfigurationError, match="HEADROOM_BEACON.*provider-zdr"):
        presets.apply_preset({"HEADROOM_PRESET": "provider-zdr", "HEADROOM_BEACON": "on"})


def test_telemetry_notice_leads_with_canonical_headroom_telemetry_off(monkeypatch):
    notice = beacon.format_telemetry_notice()
    assert "HEADROOM_TELEMETRY=off" in notice
    assert "HEADROOM_BEACON=off" in notice
