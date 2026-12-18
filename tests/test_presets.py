"""HEADROOM_PRESET: one setting that configures Headroom for a deployment type."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from headroom import presets
from headroom.cli.doctor import check_preset
from headroom.exceptions import ConfigurationError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # conftest scrubs HEADROOM_*; these two fall outside that prefix.
    for var in ("ROUTEMEGOOD_PERSIST", "_HEADROOM_PRESET_SET"):
        monkeypatch.delenv(var, raising=False)


@pytest.mark.parametrize("name", sorted(presets.PRESETS))
def test_each_preset_sets_its_variables(name):
    env = {presets.PRESET_ENV: name}
    assert presets.apply_preset(env) == name
    for var, value in presets.PRESETS[name].items():
        assert env[var] == value


@pytest.mark.parametrize("name", ["provider", "gateway-stateless"])
def test_explicit_environment_wins(name):
    env = {presets.PRESET_ENV: name, "HEADROOM_DISABLE_KOMPRESS": "0"}
    presets.apply_preset(env)
    assert env["HEADROOM_DISABLE_KOMPRESS"] == "0"
    sources = {var: source for var, _, source in presets.preset_sources(env)}
    assert sources["HEADROOM_DISABLE_KOMPRESS"] == "environment"


def test_gateway_stateless_keeps_ccr_in_memory():
    # no_content refuses a shared store, so the preset pins CCR to memory.
    env = {presets.PRESET_ENV: "gateway-stateless"}
    presets.apply_preset(env)
    assert env["HEADROOM_CCR_BACKEND"] == "memory"
    assert env["HEADROOM_STATE"] == "no_content"


def test_gateway_stateless_refuses_a_shared_session_store():
    # Shared transcripts with replica-local CCR: a replica replaying another
    # replica's transcript could not retrieve the tool output behind a marker.
    env = {
        presets.PRESET_ENV: "gateway-stateless",
        "HEADROOM_COMPRESS_SESSION_STORE": "redis://:secret@cache:6379/0",
    }
    with pytest.raises(ConfigurationError, match="HEADROOM_PRESET=provider") as err:
        presets.apply_preset(env)
    assert "HEADROOM_COMPRESS_SESSION_STORE" in str(err.value)
    assert "secret" not in str(err.value)


def test_gateway_stateless_accepts_a_shared_store_with_shared_ccr():
    env = {
        presets.PRESET_ENV: "gateway-stateless",
        "HEADROOM_COMPRESS_SESSION_STORE": "redis://cache:6379/0",
        "HEADROOM_CCR_BACKEND": "redis",
    }
    assert presets.apply_preset(env) == "gateway-stateless"


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("HEADROOM_CCR_BACKEND", "redis"),
        ("HEADROOM_COMPRESS_SESSION_STORE", "redis://cache:6379/0"),
        ("HEADROOM_LOG_MESSAGES", "1"),
        ("HEADROOM_CODEX_WIRE_DEBUG", "1"),
        ("HEADROOM_LOG_PAYLOAD_PREVIEW", "1"),
        ("HEADROOM_PROBE_RECORD_DIR", "/var/tmp/probe"),
        ("HEADROOM_DEBUG_PREFIX_MISMATCH", "/var/tmp/mismatch"),
        ("HEADROOM_PREFIX_STATE_FILE", "/var/tmp/prefix-state.json"),
        ("HEADROOM_DEBUG_DUMP", "full"),
        ("HEADROOM_STATELESS", "0"),
        ("HEADROOM_STATE", "full"),
        ("HEADROOM_TELEMETRY", "on"),
    ],
)
def test_provider_zdr_refuses_loosening(var, value):
    with pytest.raises(ConfigurationError, match=f"{var}.*provider-zdr") as err:
        presets.apply_preset({presets.PRESET_ENV: "provider-zdr", var: value})
    assert repr(value) not in str(err.value)  # store URLs hold passwords


@pytest.mark.parametrize("value", [" ", "\t", "/var/tmp/mismatch"])
def test_provider_zdr_never_writes_a_prefix_mismatch_dump(value, monkeypatch, tmp_path):
    from headroom.proxy.handlers.anthropic import _dump_prefix_mismatch

    monkeypatch.chdir(tmp_path)  # a blank directory name resolves here
    monkeypatch.setenv(presets.PRESET_ENV, "provider-zdr")
    monkeypatch.setenv("HEADROOM_DEBUG_PREFIX_MISMATCH", value)
    try:
        presets.apply_preset(os.environ)
    except ConfigurationError:
        return  # refused at startup
    user = {"role": "user", "content": "secret plan"}
    _dump_prefix_mismatch("req1", [user, {"role": "assistant", "content": "a"}], [user])
    assert not any(tmp_path.rglob("*"))


def test_unknown_preset_lists_valid_names():
    with pytest.raises(ConfigurationError, match="laptop, provider, gateway-stateless"):
        presets.apply_preset({presets.PRESET_ENV: "zdr"})


def test_reapplying_keeps_preset_as_source():
    # A re-exec'd proxy or uvicorn worker inherits what the preset set.
    env = {presets.PRESET_ENV: "provider-zdr"}
    presets.apply_preset(env)
    presets.apply_preset(env)
    assert {source for _, _, source in presets.preset_sources(env)} == {"preset"}


def _run_proxy_cli(args, env):
    from click.testing import CliRunner

    from headroom.cli.main import main

    captured = {}

    def fake_run_server(config, **kwargs):
        captured["config"] = config

    # The preset writes os.environ directly; put it back afterwards.
    with patch.dict(os.environ), patch("headroom.proxy.server.run_server", fake_run_server):
        result = CliRunner().invoke(main, ["proxy", *args], env=env)
    return result, captured.get("config")


def test_cli_preset_reaches_proxy_config(monkeypatch):
    pytest.importorskip("fastapi")
    result, config = _run_proxy_cli(["--preset", "provider"], {})
    assert result.exit_code == 0, result.output
    assert config.disable_kompress is True


@pytest.mark.parametrize("value", ["1", " true ", "YES", "On "])
def test_cli_and_preset_agree_on_stateless_values(value):
    pytest.importorskip("fastapi")
    env = {presets.PRESET_ENV: "provider-zdr", "HEADROOM_STATELESS": value}
    result, config = _run_proxy_cli([], env)
    assert result.exit_code == 0, result.output
    assert config.stateless is True and config.log_file is None


def test_cli_refuses_loosening_with_exit_2():
    pytest.importorskip("fastapi")
    result, config = _run_proxy_cli(
        [], {presets.PRESET_ENV: "provider-zdr", "HEADROOM_CCR_BACKEND": "redis"}
    )
    assert result.exit_code == 2
    assert "HEADROOM_CCR_BACKEND" in result.output and config is None


@pytest.mark.parametrize(
    ("flag", "var"),
    [
        ("--log-messages", "HEADROOM_LOG_MESSAGES"),
        ("--telemetry", "HEADROOM_TELEMETRY"),
        ("--codex-wire-debug", "HEADROOM_CODEX_WIRE_DEBUG"),
    ],
)
def test_cli_refuses_content_keeping_flags(flag, var):
    pytest.importorskip("fastapi")
    result, _ = _run_proxy_cli([flag], {presets.PRESET_ENV: "provider-zdr"})
    assert result.exit_code == 2
    assert var in result.output


def test_worker_app_factory_applies_preset(monkeypatch):
    pytest.importorskip("fastapi")
    from headroom.proxy import server

    monkeypatch.setenv(presets.PRESET_ENV, "gateway-stateless")
    monkeypatch.setattr(server, "create_app", lambda config: config)
    with patch.dict(os.environ):
        config = server.create_app_from_env()
        assert os.environ["HEADROOM_STATELESS"] == "1"
    assert config.stateless is True  # no file logging
    assert config.disable_kompress is True


def test_doctor_shows_sources():
    check = check_preset({presets.PRESET_ENV: "provider", "HEADROOM_CCR_BACKEND": "redis"})
    assert check.summary.startswith("provider")
    assert "HEADROOM_DISABLE_KOMPRESS=1 (preset)" in check.hint
    assert "HEADROOM_CCR_BACKEND=redis (environment)" in check.hint
    assert "HEADROOM_STATELESS=(unset) (default)" in check.hint
    assert check_preset({presets.PRESET_ENV: "nope"}).status == "fail"
    refused = {presets.PRESET_ENV: "provider-zdr", "HEADROOM_CCR_BACKEND": "redis"}
    assert check_preset(refused).status == "fail"
