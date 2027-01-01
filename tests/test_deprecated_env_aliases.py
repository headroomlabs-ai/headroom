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
    import os

    env_vars = (
        "HEADROOM_STATE",
        "HEADROOM_STATELESS",
        "_HEADROOM_CLI_STATELESS",
        "HEADROOM_TOIN_BACKEND",
        "HEADROOM_BEACON",
        "HEADROOM_TELEMETRY",
        "HEADROOM_OFFLINE",
        "DO_NOT_TRACK",
        "HEADROOM_PRESET",
        "_HEADROOM_PRESET_SET",
        "HEADROOM_CACHE_TTL_LEARN",
        "HEADROOM_CACHE_TTL_OBS_PATH",
    )
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)
    paths.set_process_stateless(False)
    yield
    for var in env_vars:
        os.environ.pop(var, None)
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


def test_cli_stateless_flag_with_log_messages_preserves_in_memory_logging(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("click")
    import os
    from unittest.mock import patch

    from click.testing import CliRunner

    from headroom.cli.main import main
    from headroom.proxy.server import _check_state_level, create_app

    captured: dict[str, object] = {}

    def fake_run_server(config, **kwargs):
        state = paths.state_level()
        if state != "full":
            _check_state_level(config, state)
        app = create_app(config)
        captured["state"] = state
        captured["config"] = config
        captured["proxy"] = app.state.proxy
        captured["env_stateless"] = os.environ.get("HEADROOM_STATELESS")
        captured["process_stateless"] = paths.process_is_stateless()
        captured["persistence_allowed"] = paths.persistence_allowed("cli_stateless_test")

    with patch("headroom.proxy.server.run_server", side_effect=fake_run_server):
        result = CliRunner().invoke(main, ["proxy", "--stateless", "--log-messages"])

    assert result.exit_code == 0, result.output
    assert captured["state"] == "full"
    assert captured["config"].stateless is True
    assert captured["config"].log_full_messages is True
    assert captured["proxy"].logger is not None
    assert captured["proxy"].logger.log_file is None
    assert captured["proxy"].logger.log_full_messages is True
    assert captured["env_stateless"] == "1"
    assert captured["process_stateless"] is True
    assert captured["persistence_allowed"] is False


def test_explicit_stateless_env_with_log_messages_still_fails_guard(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("click")
    from unittest.mock import patch

    from click.testing import CliRunner

    from headroom.cli.main import main
    from headroom.proxy.server import _check_state_level

    monkeypatch.setenv("HEADROOM_STATELESS", "1")

    def fake_run_server(config, **kwargs):
        state = paths.state_level()
        if state != "full":
            _check_state_level(config, state)

    with patch("headroom.proxy.server.run_server", side_effect=fake_run_server):
        result = CliRunner().invoke(main, ["proxy", "--stateless", "--log-messages"])

    assert result.exit_code != 0
    assert isinstance(result.exception, ConfigurationError)
    assert "HEADROOM_STATE=no_content" in str(result.exception)


def test_cli_stateless_flag_with_state_full_propagates_to_child_process(monkeypatch):
    """With HEADROOM_STATE=full and HEADROOM_STATELESS unset, `headroom proxy --stateless`
    must keep full retention for in-memory logging while propagating statelessness to
    fresh child processes so workspace writes stay blocked."""
    pytest.importorskip("fastapi")
    pytest.importorskip("click")
    import json
    import os
    import subprocess
    import sys
    from unittest.mock import patch

    from click.testing import CliRunner

    from headroom.cli.main import main
    from headroom.proxy.server import _check_state_level, create_app

    monkeypatch.setenv("HEADROOM_STATE", "full")
    monkeypatch.delenv("HEADROOM_STATELESS", raising=False)

    captured: dict[str, object] = {}

    def fake_run_server(config, **kwargs):
        state = paths.state_level()
        if state != "full":
            _check_state_level(config, state)
        app = create_app(config)
        captured["state"] = state
        captured["config"] = config
        captured["proxy"] = app.state.proxy
        captured["child_env"] = dict(os.environ)

    with patch("headroom.proxy.server.run_server", side_effect=fake_run_server):
        result = CliRunner().invoke(main, ["proxy", "--stateless", "--log-messages"])

    assert result.exit_code == 0, result.output
    assert captured["state"] == "full"
    assert captured["config"].stateless is True
    assert captured["config"].log_full_messages is True
    assert captured["proxy"].logger is not None
    assert captured["proxy"].logger.log_file is None
    assert captured["proxy"].logger.log_full_messages is True

    child_code = (
        "import json; from headroom import paths; "
        "print(json.dumps({"
        "'process_is_stateless': paths.process_is_stateless(), "
        "'persistence_allowed': paths.persistence_allowed('child_workspace_write'), "
        "'state_level': paths.state_level(), "
        "'logs_content': paths.logs_content()"
        "}))"
    )
    child_proc = subprocess.run(
        [sys.executable, "-c", child_code],
        env=captured["child_env"],
        capture_output=True,
        text=True,
        check=True,
    )
    child_result = json.loads(child_proc.stdout.strip())
    assert child_result == {
        "process_is_stateless": True,
        "persistence_allowed": False,
        "state_level": "full",
        "logs_content": True,
    }


@pytest.mark.parametrize("initial_state", ["full", None])
def test_second_proxy_without_stateless_flag_preserves_inherited_cli_stateless_marker(
    monkeypatch, initial_state
):
    """When a child starts a second `headroom proxy` without repeating `--stateless`,
    the inherited `_HEADROOM_CLI_STATELESS=1` marker must be preserved for both
    `HEADROOM_STATE=full` and unset `HEADROOM_STATE` so fresh descendants keep
    blocking persistence while allowing in-memory logging."""
    pytest.importorskip("fastapi")
    pytest.importorskip("click")
    import json
    import os
    import subprocess
    import sys
    from unittest.mock import patch

    from click.testing import CliRunner

    from headroom.cli.main import main
    from headroom.proxy.server import _check_state_level, create_app

    if initial_state is None:
        monkeypatch.delenv("HEADROOM_STATE", raising=False)
    else:
        monkeypatch.setenv("HEADROOM_STATE", initial_state)
    monkeypatch.delenv("HEADROOM_STATELESS", raising=False)
    monkeypatch.delenv("_HEADROOM_CLI_STATELESS", raising=False)

    first_captured: dict[str, object] = {}

    def capture_first(config, **kwargs):
        state = paths.state_level()
        if state != "full":
            _check_state_level(config, state)
        first_captured["env"] = dict(os.environ)

    with patch("headroom.proxy.server.run_server", side_effect=capture_first):
        first_result = CliRunner().invoke(main, ["proxy", "--stateless"])

    assert first_result.exit_code == 0, first_result.output
    inherited_env = first_captured["env"]
    assert inherited_env.get("_HEADROOM_CLI_STATELESS") == "1"
    assert inherited_env.get("HEADROOM_STATELESS") == "1"

    # Simulate a child process starting a second proxy without repeating --stateless.
    paths.set_process_stateless(False)
    monkeypatch.delenv("HEADROOM_STATE", raising=False)
    monkeypatch.delenv("HEADROOM_STATELESS", raising=False)
    monkeypatch.delenv("_HEADROOM_CLI_STATELESS", raising=False)
    monkeypatch.delenv("HEADROOM_TOIN_BACKEND", raising=False)
    for key in (
        "HEADROOM_STATE",
        "HEADROOM_STATELESS",
        "_HEADROOM_CLI_STATELESS",
        "HEADROOM_TOIN_BACKEND",
    ):
        if key in inherited_env:
            monkeypatch.setenv(key, inherited_env[key])

    second_captured: dict[str, object] = {}

    def capture_second(config, **kwargs):
        state = paths.state_level()
        if state != "full":
            _check_state_level(config, state)
        app = create_app(config)
        second_captured["state"] = state
        second_captured["stateless"] = config.stateless
        second_captured["log_full_messages"] = config.log_full_messages
        second_captured["log_file"] = app.state.proxy.logger.log_file
        second_captured["env"] = dict(os.environ)

    with patch("headroom.proxy.server.run_server", side_effect=capture_second):
        second_result = CliRunner().invoke(main, ["proxy", "--log-messages"])

    assert second_result.exit_code == 0, second_result.output
    assert second_captured["state"] == "full"
    assert second_captured["stateless"] is True
    assert second_captured["log_full_messages"] is True
    assert second_captured["log_file"] is None
    descendant_env = second_captured["env"]
    assert descendant_env.get("_HEADROOM_CLI_STATELESS") == "1"
    assert descendant_env.get("HEADROOM_STATELESS") == "1"

    descendant_code = (
        "import json; from headroom import paths; "
        "print(json.dumps({"
        "'process_is_stateless': paths.process_is_stateless(), "
        "'persistence_allowed': paths.persistence_allowed('descendant_workspace_write'), "
        "'state_level': paths.state_level(), "
        "'logs_content': paths.logs_content()"
        "}))"
    )
    descendant_proc = subprocess.run(
        [sys.executable, "-c", descendant_code],
        env=descendant_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(descendant_proc.stdout.strip()) == {
        "process_is_stateless": True,
        "persistence_allowed": False,
        "state_level": "full",
        "logs_content": True,
    }


def test_ttl_observations_honor_state_full_override_and_stateless_no_write(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from headroom.cache import ttl_observations

    obs_path = tmp_path / "observations.jsonl"
    monkeypatch.setenv("HEADROOM_CACHE_TTL_LEARN", "1")
    monkeypatch.setenv("HEADROOM_CACHE_TTL_OBS_PATH", str(obs_path))

    # Canonical HEADROOM_STATE=full overrides deprecated HEADROOM_STATELESS=1.
    monkeypatch.setenv("HEADROOM_STATE", "full")
    monkeypatch.setenv("HEADROOM_STATELESS", "1")
    ttl_observations.record_cache_observation(
        provider="openai",
        model="fixture",
        attribution=SimpleNamespace(reason="hit", is_miss=False),
    )
    assert obs_path.exists()
    rows = [json.loads(line) for line in obs_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["model"] == "fixture"

    # Stateless via deprecated alias, HEADROOM_STATE=no_content, or process flag suppresses writes.
    obs_path.unlink()
    monkeypatch.delenv("HEADROOM_STATE", raising=False)
    monkeypatch.setenv("HEADROOM_STATELESS", "1")
    ttl_observations.record_cache_observation(
        provider="openai", model="fixture", attribution=SimpleNamespace()
    )
    assert not obs_path.exists()

    monkeypatch.delenv("HEADROOM_STATELESS", raising=False)
    monkeypatch.setenv("HEADROOM_STATE", "no_content")
    ttl_observations.record_cache_observation(
        provider="openai", model="fixture", attribution=SimpleNamespace()
    )
    assert not obs_path.exists()

    monkeypatch.delenv("HEADROOM_STATE", raising=False)
    paths.set_process_stateless(True)
    ttl_observations.record_cache_observation(
        provider="openai", model="fixture", attribution=SimpleNamespace()
    )
    assert not obs_path.exists()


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


def test_telemetry_off_overrides_beacon_on_and_warns_once(monkeypatch, env_logs):
    _, beacon_log = env_logs
    monkeypatch.setenv("HEADROOM_BEACON", "on")
    monkeypatch.setenv("HEADROOM_TELEMETRY", "off")

    assert beacon.is_telemetry_enabled() is False
    assert beacon.is_beacon_enabled() is False
    assert beacon.beacon_off_reason() == "HEADROOM_TELEMETRY=off"
    warnings = [m for m in beacon_log.messages if "telemetry_env_deprecated" in m]
    assert len(warnings) == 1


def test_telemetry_on_never_enables_beacon_when_beacon_off(monkeypatch):
    monkeypatch.setenv("HEADROOM_TELEMETRY", "on")
    monkeypatch.setenv("HEADROOM_BEACON", "off")

    assert beacon.is_telemetry_enabled() is True
    assert beacon.is_beacon_enabled() is False
    assert beacon.beacon_off_reason() == "HEADROOM_BEACON=off"


def test_telemetry_notice_leads_with_canonical_headroom_telemetry_off(monkeypatch):
    notice = beacon.format_telemetry_notice()
    assert "HEADROOM_TELEMETRY=off" in notice
    assert "HEADROOM_BEACON=off" in notice
