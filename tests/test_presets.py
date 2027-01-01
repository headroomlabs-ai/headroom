"""HEADROOM_PRESET: one setting that configures Headroom for a deployment type."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from headroom import presets
from headroom.cache.compression_store import refuse_shared_store_when_stateless
from headroom.cli.doctor import check_preset
from headroom.exceptions import ConfigurationError
from headroom.paths import stateless_env_enabled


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


@pytest.mark.parametrize("name", sorted(presets.PRESETS))
@pytest.mark.parametrize("operator", [None, "0"])
def test_a_preset_that_turns_kompress_off_turns_lite_on(name, operator, monkeypatch):
    """What a proxy under the preset does to installer noise, not just the
    variable: the router built from the preset's environment cuts it."""
    from headroom.transforms.content_router import ContentRouter

    env = {presets.PRESET_ENV: name}
    if operator is not None:
        env["HEADROOM_LITE"] = operator
    presets.apply_preset(env)
    monkeypatch.delenv("HEADROOM_LITE", raising=False)
    if "HEADROOM_LITE" in env:
        monkeypatch.setenv("HEADROOM_LITE", env["HEADROOM_LITE"])
    noise = (
        "Requirement already satisfied: six in /usr/lib/python3\nSuccessfully installed foo-1.0\n"
    )

    cut = ContentRouter()._lite_tool_output(noise, "call_1", "Bash", excluded=False)

    if operator is None and "HEADROOM_DISABLE_KOMPRESS" in presets.PRESETS[name]:
        assert "Successfully installed foo-1.0" in cut
        assert "Requirement already satisfied" not in cut
    else:
        assert cut is None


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


@pytest.mark.parametrize(
    "shared",
    [
        {
            "HEADROOM_CCR_BACKEND": "redis",
            "HEADROOM_COMPRESS_SESSION_STORE": "redis://cache:6379/0",
        },
        {"HEADROOM_CCR_BACKEND": "redis"},
    ],
    ids=["redis-ccr-and-session-store", "redis-ccr"],
)
def test_gateway_stateless_refuses_what_the_stateless_startup_guard_refuses(shared):
    # The preset turns stateless mode on, and startup then refuses any shared
    # store (refuse_shared_store_when_stateless); the preset and doctor must too.
    env = {presets.PRESET_ENV: "gateway-stateless", **shared}
    with pytest.raises(ConfigurationError, match="HEADROOM_PRESET=provider"):
        presets.apply_preset(env)
    assert check_preset({presets.PRESET_ENV: "gateway-stateless", **shared}).status == "fail"
    with pytest.raises(ConfigurationError):
        refuse_shared_store_when_stateless(stateless_env_enabled(env["HEADROOM_STATELESS"]), env)


def _startup_is_stateless(env, monkeypatch):
    # What startup decides: HEADROOM_STATELESS or any HEADROOM_STATE but full.
    from headroom import paths

    for var in ("HEADROOM_STATELESS", "HEADROOM_STATE"):
        monkeypatch.delenv(var, raising=False)
        if var in env:
            monkeypatch.setenv(var, env[var])
    return paths.process_is_stateless()


def test_gateway_stateless_accepts_a_shared_store_with_shared_ccr_when_stateful(monkeypatch):
    # The preset sets HEADROOM_STATE=no_content, which implies stateless mode,
    # so turning stateless mode off takes HEADROOM_STATE=full as well.
    env = {
        presets.PRESET_ENV: "gateway-stateless",
        "HEADROOM_COMPRESS_SESSION_STORE": "redis://cache:6379/0",
        "HEADROOM_CCR_BACKEND": "redis",
        "HEADROOM_STATELESS": "0",
        "HEADROOM_STATE": "full",
    }
    assert presets.apply_preset(env) == "gateway-stateless"
    assert check_preset(dict(env)).status == "pass"
    refuse_shared_store_when_stateless(_startup_is_stateless(env, monkeypatch), env)


def test_gateway_stateless_refuses_a_shared_store_while_its_state_level_stays_stateless(
    monkeypatch,
):
    # HEADROOM_STATELESS=0 alone leaves the preset's HEADROOM_STATE=no_content,
    # which startup treats as stateless and so refuses the shared store.
    env = {
        presets.PRESET_ENV: "gateway-stateless",
        "HEADROOM_COMPRESS_SESSION_STORE": "redis://cache:6379/0",
        "HEADROOM_CCR_BACKEND": "redis",
        "HEADROOM_STATELESS": "0",
    }
    shell = dict(env)
    with pytest.raises(ConfigurationError, match="HEADROOM_PRESET=provider"):
        presets.apply_preset(env)
    assert check_preset(shell).status == "fail"
    with pytest.raises(ConfigurationError):
        refuse_shared_store_when_stateless(_startup_is_stateless(env, monkeypatch), env)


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


@pytest.mark.parametrize("ccr", ["memory", "sqlite", "SQLite "])
@pytest.mark.parametrize("stateless", [None, "1", "0"])
def test_gateway_stateless_refuses_a_shared_store_with_replica_local_ccr(ccr, stateless):
    # SQLite is a file on one replica, and stateless mode replaces it with
    # memory: either way another replica cannot retrieve the tool output.
    env = {
        presets.PRESET_ENV: "gateway-stateless",
        "HEADROOM_COMPRESS_SESSION_STORE": "redis://cache:6379/0",
        "HEADROOM_CCR_BACKEND": ccr,
    }
    if stateless is not None:
        env["HEADROOM_STATELESS"] = stateless
    with pytest.raises(ConfigurationError, match="HEADROOM_PRESET=provider"):
        presets.apply_preset(env)


def test_doctor_refuses_what_startup_refuses():
    # Startup fills in the preset's defaults before validating; doctor must too.
    env = {
        presets.PRESET_ENV: "gateway-stateless",
        "HEADROOM_COMPRESS_SESSION_STORE": "redis://cache:6379/0",
    }
    check = check_preset(env)
    assert check.status == "fail"
    assert "HEADROOM_COMPRESS_SESSION_STORE" in check.summary
    assert "HEADROOM_CCR_BACKEND" not in env  # doctor only reads the shell


@pytest.mark.parametrize(
    ("args", "env"),
    [
        (["--no-telemetry"], {"HEADROOM_TELEMETRY": "on"}),
        (["--stateless"], {"HEADROOM_STATELESS": "0"}),
    ],
    ids=["no-telemetry", "stateless"],
)
def test_cli_validates_the_values_its_flags_resolve(args, env):
    pytest.importorskip("fastapi")
    result, config = _run_proxy_cli(
        ["--preset", "provider-zdr", *args], {presets.PRESET_ENV: "", **env}
    )
    assert result.exit_code == 0, result.output
    assert config.stateless is True


def test_cli_refuses_a_provider_zdr_stateless_opt_out_from_the_environment():
    # HEADROOM_STATE=no_content keeps the process stateless, but the operator's
    # HEADROOM_STATELESS=0 is still refused, as doctor and the worker factory do.
    pytest.importorskip("fastapi")
    env = {presets.PRESET_ENV: "provider-zdr", "HEADROOM_STATELESS": "0"}
    result, config = _run_proxy_cli([], env)
    assert result.exit_code == 2, result.output
    assert "HEADROOM_STATELESS" in result.output and config is None


def test_cli_reports_an_unknown_state_level_as_a_usage_error():
    pytest.importorskip("fastapi")
    env = {presets.PRESET_ENV: "provider-zdr", "HEADROOM_STATE": "no-content"}
    result, config = _run_proxy_cli([], env)
    assert result.exit_code == 2, result.output
    assert "HEADROOM_STATE='no-content' is not a state level" in result.output
    assert config is None


@pytest.mark.parametrize(
    ("exported", "locked"), [(False, False), (True, True)], ids=["preset", "export"]
)
def test_settings_schema_locks_only_operator_exports(exported, locked, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv(presets.PRESET_ENV, "provider")
    if exported:
        monkeypatch.setenv("HEADROOM_DISABLE_KOMPRESS", "1")
    with patch.dict(os.environ):
        presets.apply_preset()
        app = create_app(ProxyConfig(optimize=False, cache_enabled=False, log_requests=False))
        client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1))
        fields = {f["env"]: f for f in client.get("/settings/schema").json()["fields"]}
    assert fields["HEADROOM_DISABLE_KOMPRESS"]["env_override"] is locked


def test_saved_kompress_setting_wins_over_the_preset(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from headroom import settings_store

    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    settings_store.save({"disable_kompress": False})
    result, config = _run_proxy_cli(["--preset", "provider"], {})
    assert result.exit_code == 0, result.output
    assert config.disable_kompress is False


@pytest.mark.parametrize(
    ("compressors", "lite", "cut"),
    [
        (None, None, True),
        ({"lite"}, None, True),
        ({"smart_crusher"}, None, False),
        (None, "0", False),
    ],
    ids=["default", "lite-selected", "lite-not-selected", "lite-off"],
)
def test_compressor_selection_limits_lite_on_v1_compress(compressors, lite, cut, monkeypatch):
    """`--preset provider --compressor smart_crusher` must leave Lite out, also
    in the router `/v1/compress` derives from the proxy's own."""
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    env = {presets.PRESET_ENV: "provider"} | ({"HEADROOM_LITE": lite} if lite else {})
    presets.apply_preset(env)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    pip = "Requirement already satisfied: six in /usr/lib/python3\n" * 20
    call = {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}
    body = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "install"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": pip + "Successfully installed foo"},
            {"role": "user", "content": "next"},
        ],
    }
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        disable_kompress=True,
        compressors=compressors,
    )
    with TestClient(create_app(config), client=("127.0.0.1", 1), base_url="http://127.0.0.1") as c:
        response = c.post("/v1/compress", json=body)

    assert response.status_code == 200
    sent = response.json()["messages"][2]["content"]
    assert "Successfully installed foo" in sent
    assert ("router:kompress_lite" in response.json()["transforms_applied"]) is cut


def test_a_bad_lite_rule_file_stops_only_a_router_that_runs_lite(monkeypatch):
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    monkeypatch.setenv("HEADROOM_LITE", "1")
    monkeypatch.setenv("HEADROOM_LITE_RULES", "/missing.yaml")

    # What `--compressor smart_crusher` builds, with the proxy's disk cache on.
    ContentRouter(ContentRouterConfig(enable_lite=False, result_cache_disk=True))
    with pytest.raises(ConfigurationError, match="missing.yaml"):
        ContentRouter(ContentRouterConfig(result_cache_disk=True))
