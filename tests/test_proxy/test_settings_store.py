"""Tests for the file-backed HEADROOM_* settings store (Phase 1).

Covers: JSON round-trip with coercion, unknown-key drop, fail-open load on a
corrupt file, atomic save, setdefault precedence (explicit export wins), the
effective-value resolution order, and secret masking in the schema/GET views.
"""

import json
import logging
import os
from dataclasses import replace

import pytest

from headroom import paths, settings_store


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Point the workspace dir (and thus settings.json) at an isolated tmp dir."""
    monkeypatch.setenv(paths.HEADROOM_WORKSPACE_DIR_ENV, str(tmp_path))
    # Ensure no per-resource override leaks in from the ambient environment.
    monkeypatch.delenv(settings_store.paths.HEADROOM_SETTINGS_PATH_ENV, raising=False)
    return tmp_path


def _clear_env(monkeypatch):
    for field in settings_store.SETTINGS:
        monkeypatch.delenv(field.env, raising=False)
    # The startup seed is process state, so it has to be reset with the
    # environment it describes.
    monkeypatch.setattr(settings_store, "_SEEDED_ENV", {})


class TestRoundTrip:
    def test_save_then_load_coerces_types(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        settings_store.save(
            {
                "port": "9898",  # str in → int out
                "target_ratio": "0.4",  # str in → float out
                "disable_kompress": "1",  # str in → bool out
                "savings_profile": "balanced",
            }
        )
        loaded = settings_store.load()
        assert loaded == {
            "port": 9898,
            "target_ratio": 0.4,
            "disable_kompress": True,
            "savings_profile": "balanced",
        }

    def test_load_drops_unknown_keys(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        path = paths.settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"port": 9000, "bogus_key": 1}', encoding="utf-8")
        assert settings_store.load() == {"port": 9000}

    def test_save_is_atomic_no_temp_left_behind(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        settings_store.save({"port": 9000})
        leftovers = [p.name for p in workspace.iterdir() if p.suffix == ".tmp"]
        assert leftovers == []
        assert paths.settings_path().exists()


class TestValidation:
    def test_validate_accepts_env_aliases(self, workspace):
        assert settings_store.validate({"HEADROOM_LOSSLESS": True, "HEADROOM_RPM": "30"}) == {
            "lossless": True,
            "rpm": 30,
        }

    def test_save_accepts_env_alias_and_persists_short_key(self, workspace):
        settings_store.save({"HEADROOM_LOSSLESS": True})

        assert settings_store.load() == {"lossless": True}

    def test_env_alias_clear_removes_short_key(self, workspace):
        settings_store.save({"lossless": True})

        settings_store.save({"HEADROOM_LOSSLESS": None})

        assert settings_store.load() == {}

    def test_conflicting_env_alias_and_short_key_rejected(self, workspace):
        with pytest.raises(settings_store.SettingsValidationError) as exc:
            settings_store.validate({"HEADROOM_LOSSLESS": True, "lossless": False})

        assert exc.value.unknown_keys == []
        assert "lossless" in exc.value.field_errors
        assert "HEADROOM_LOSSLESS" in exc.value.field_errors["lossless"]

    def test_same_env_alias_and_short_key_value_is_accepted(self, workspace):
        assert settings_store.validate({"HEADROOM_LOSSLESS": True, "lossless": True}) == {
            "lossless": True
        }

    def test_save_rejects_unknown_key(self, workspace):
        with pytest.raises(settings_store.SettingsValidationError) as exc:
            settings_store.save({"nope": 1})
        assert exc.value.unknown_keys == ["nope"]

    def test_save_rejects_out_of_range(self, workspace):
        with pytest.raises(settings_store.SettingsValidationError) as exc:
            settings_store.save({"target_ratio": 5.0})
        assert "target_ratio" in exc.value.field_errors

    def test_save_rejects_bad_enum(self, workspace):
        with pytest.raises(settings_store.SettingsValidationError) as exc:
            settings_store.save({"savings_profile": "nonsense"})
        assert "savings_profile" in exc.value.field_errors

    def test_memory_backend_accepts_only_supported_backends(self):
        assert settings_store.validate({"memory_backend": "local"}) == {"memory_backend": "local"}
        assert settings_store.validate({"memory_backend": "qdrant-neo4j"}) == {
            "memory_backend": "qdrant-neo4j"
        }

        with pytest.raises(settings_store.SettingsValidationError) as exc:
            settings_store.validate({"memory_backend": "unsupported"})
        assert "memory_backend" in exc.value.field_errors

    def test_save_rejects_non_numeric(self, workspace):
        with pytest.raises(settings_store.SettingsValidationError) as exc:
            settings_store.save({"rpm": "abc"})
        assert "rpm" in exc.value.field_errors

    def test_save_rejects_non_finite_float(self, workspace):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(settings_store.SettingsValidationError) as exc:
                settings_store.save({"budget": bad})
            assert "budget" in exc.value.field_errors

    def test_optional_bool_empty_string_coerces_to_none(self, workspace):
        # Empty optional-bool means "inherit" -> dropped, not forced to False.
        assert settings_store.validate({"disable_kompress_anthropic": ""}) == {}
        # A plain bool empty string still coerces to False.
        assert settings_store.validate({"disable_kompress": ""}) == {"disable_kompress": False}


class TestFailOpen:
    def test_corrupt_json_returns_empty(self, workspace):
        path = paths.settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not valid json", encoding="utf-8")
        assert settings_store.load() == {}

    def test_non_object_json_returns_empty(self, workspace):
        path = paths.settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("[1, 2, 3]", encoding="utf-8")
        assert settings_store.load() == {}

    def test_missing_file_returns_empty(self, workspace):
        assert settings_store.load() == {}


class TestApplyToEnviron:
    def test_setdefault_fills_unset_env(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        settings_store.apply_to_environ({"port": 9898, "disable_kompress": True})
        assert os.environ["HEADROOM_PORT"] == "9898"
        assert os.environ["HEADROOM_DISABLE_KOMPRESS"] == "1"

    def test_explicit_export_wins(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        monkeypatch.setenv("HEADROOM_PORT", "7777")
        settings_store.apply_to_environ({"port": 9898})
        assert os.environ["HEADROOM_PORT"] == "7777"

    def test_bool_false_serializes_to_zero(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        settings_store.apply_to_environ({"code_aware_enabled": False})
        assert os.environ["HEADROOM_CODE_AWARE_ENABLED"] == "0"


class TestEffectiveValues:
    def test_default_then_file_then_env(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        # default
        assert settings_store.effective_values()["savings_profile"] == "coding"
        # file overrides default
        settings_store.save({"savings_profile": "balanced"})
        assert settings_store.effective_values()["savings_profile"] == "balanced"
        # env overrides file
        monkeypatch.setenv("HEADROOM_SAVINGS_PROFILE", "general")
        assert settings_store.effective_values()["savings_profile"] == "general"

    def test_runtime_values_override_environment(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        monkeypatch.setenv("HEADROOM_LOSSLESS", "0")

        values = settings_store.effective_values(runtime_values={"lossless": True})

        assert values["lossless"] is True

    def test_schema_marks_runtime_difference_without_mislabeling_seeded_env(
        self, workspace, monkeypatch
    ):
        _clear_env(monkeypatch)
        monkeypatch.setenv("HEADROOM_MODE", "cache")
        monkeypatch.setenv("HEADROOM_LOSSLESS", "0")

        schema = settings_store.to_schema(
            runtime_values={"mode": "token", "lossless": True},
            env_override_exclusions={"HEADROOM_MODE", "HEADROOM_LOSSLESS"},
        )
        by_key = {field["key"]: field for field in schema["fields"]}

        assert by_key["mode"]["value"] == "token"
        assert by_key["mode"]["runtime_override"] is True
        assert by_key["mode"]["env_override"] is False
        assert by_key["lossless"]["value"] is True
        assert by_key["lossless"]["runtime_override"] is True
        assert by_key["lossless"]["env_override"] is False

    def test_schema_keeps_explicit_environment_override(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        monkeypatch.setenv("HEADROOM_LOSSLESS", "1")

        schema = settings_store.to_schema(runtime_values={"lossless": True})
        lossless = next(field for field in schema["fields"] if field["key"] == "lossless")

        assert lossless["value"] is True
        assert lossless["runtime_override"] is False
        assert lossless["env_override"] is True

    def test_schema_does_not_call_a_seeded_stored_value_an_env_override(
        self, workspace, monkeypatch
    ):
        # Issue #4320: apply_to_environ seeds the stored value into os.environ at
        # startup, which made the GUI's own saved setting look like an operator
        # export and locked it. It is only an override when Headroom did not
        # insert the value.
        _clear_env(monkeypatch)
        settings_store.save({"mode": "token"})

        settings_store.apply_to_environ(settings_store.load())
        field = next(f for f in settings_store.to_schema()["fields"] if f["key"] == "mode")
        assert field["env_override"] is False

        monkeypatch.setenv("HEADROOM_MODE", "cache")
        field = next(f for f in settings_store.to_schema()["fields"] if f["key"] == "mode")
        assert field["env_override"] is True

    def test_schema_keeps_a_seed_an_override_out_after_a_later_save(self, workspace, monkeypatch):
        # The seed stays Headroom's own value when the file changes under it.
        # Comparing the env value with the stored value would report the
        # stale seed as an operator export and lock the setting until restart.
        _clear_env(monkeypatch)
        settings_store.save({"mode": "token"})
        settings_store.apply_to_environ(settings_store.load())

        settings_store.save({"mode": "cache"})

        field = next(f for f in settings_store.to_schema()["fields"] if f["key"] == "mode")
        assert field["env_override"] is False
        # The startup seed is still the effective value until a restart.
        assert field["value"] == "token"

    def test_schema_reports_an_equal_valued_external_export_as_an_override(
        self, workspace, monkeypatch
    ):
        # An operator export that carries the same text as the settings file
        # still wins at startup, so the dashboard has to keep the setting
        # locked rather than offer an edit that cannot take effect.
        _clear_env(monkeypatch)
        settings_store.save({"mode": "token"})
        monkeypatch.setenv("HEADROOM_MODE", "token")

        settings_store.apply_to_environ(settings_store.load())

        field = next(f for f in settings_store.to_schema()["fields"] if f["key"] == "mode")
        assert field["env_override"] is True
        assert settings_store.seeded_environment().get("HEADROOM_MODE") is None


class TestSecretMasking:
    def test_schema_and_stored_mask_secret(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        # No curated knob is secret; synthesize one to exercise the masking path.
        base_field = next(f for f in settings_store.SETTINGS if f.key == "log_file")
        secret_field = replace(base_field, secret=True)
        registry = tuple(
            secret_field if f.key == "log_file" else f for f in settings_store.SETTINGS
        )
        monkeypatch.setattr(settings_store, "SETTINGS", registry)
        monkeypatch.setattr(settings_store, "_BY_KEY", {f.key: f for f in registry})
        monkeypatch.setattr(settings_store, "_BY_ENV", {f.env: f for f in registry})
        settings_store.save({"log_file": "/tmp/secret.log"})

        stored = settings_store.stored_values()
        assert stored["log_file"] == settings_store._MASK

        schema = settings_store.to_schema()
        log_field = next(f for f in schema["fields"] if f["key"] == "log_file")
        assert log_field["value"] == settings_store._MASK
        assert log_field["stored"] == settings_store._MASK
        # unmasked read still returns the real value for internal callers
        assert settings_store.stored_values(mask_secrets=False)["log_file"] == "/tmp/secret.log"

    def test_schema_lists_all_keys_as_restart_required(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        schema = settings_store.to_schema()
        assert schema["needs_restart_keys"] == [f.key for f in settings_store.SETTINGS]
        assert "Compression" in schema["groups"]

    def test_anthropic_extra_headers_retain_on_mask(self, workspace, monkeypatch):
        """Saving _MASK for anthropic_extra_headers retains the stored value."""
        _clear_env(monkeypatch)
        settings_store.save({"anthropic_extra_headers": '{"Api-Key": "secret123"}'})
        stored = settings_store.load()
        assert stored.get("anthropic_extra_headers") == '{"Api-Key": "secret123"}'

        settings_store.save({"anthropic_extra_headers": settings_store._MASK})
        stored = settings_store.load()
        assert stored.get("anthropic_extra_headers") == '{"Api-Key": "secret123"}', (
            "Saving _MASK should retain the stored value, not overwrite it"
        )

    def test_anthropic_extra_headers_retain_on_env_alias_mask(self, workspace, monkeypatch):
        """Saving _MASK through the env alias retains the stored value."""
        _clear_env(monkeypatch)
        settings_store.save({"anthropic_extra_headers": '{"Api-Key": "secret123"}'})

        settings_store.save({"ANTHROPIC_TARGET_API_HEADERS": settings_store._MASK})

        assert settings_store.load().get("anthropic_extra_headers") == '{"Api-Key": "secret123"}'

    def test_anthropic_extra_headers_clear_on_none(self, workspace, monkeypatch):
        """Saving None for anthropic_extra_headers removes it."""
        _clear_env(monkeypatch)
        settings_store.save({"anthropic_extra_headers": '{"Api-Key": "secret123"}'})
        stored = settings_store.load()
        assert "anthropic_extra_headers" in stored

        settings_store.save({"anthropic_extra_headers": None})
        stored = settings_store.load()
        assert "anthropic_extra_headers" not in stored

    def test_anthropic_extra_headers_json_validation_roundtrip(self, workspace, monkeypatch):
        """JSON header-map values are canonical and round-trip correctly."""
        _clear_env(monkeypatch)
        settings_store.save({"anthropic_extra_headers": '{"Z-Header": "val", "A-Header": "val2"}'})
        stored = settings_store.load()
        canonical = json.dumps({"A-Header": "val2", "Z-Header": "val"}, sort_keys=True)
        assert stored.get("anthropic_extra_headers") == canonical

    def test_anthropic_extra_headers_invalid_json_raises(self, workspace, monkeypatch):
        """Invalid JSON in anthropic_extra_headers field raises SettingsValidationError."""
        _clear_env(monkeypatch)
        from headroom.settings_store import SettingsValidationError

        with pytest.raises(SettingsValidationError) as exc_info:
            settings_store.save({"anthropic_extra_headers": "not json"})
        assert "anthropic_extra_headers" in exc_info.value.field_errors

    def test_anthropic_extra_headers_non_string_values_raises(self, workspace, monkeypatch):
        """Header-map JSON with non-string values raises SettingsValidationError."""
        _clear_env(monkeypatch)
        from headroom.settings_store import SettingsValidationError

        with pytest.raises(SettingsValidationError) as exc_info:
            settings_store.save({"anthropic_extra_headers": '{"header": 123}'})
        assert "anthropic_extra_headers" in exc_info.value.field_errors

    def test_anthropic_extra_headers_non_object_raises(self, workspace, monkeypatch):
        """Header-map with non-object JSON raises SettingsValidationError."""
        _clear_env(monkeypatch)
        from headroom.settings_store import SettingsValidationError

        with pytest.raises(SettingsValidationError) as exc_info:
            settings_store.save({"anthropic_extra_headers": '["header", "value"]'})
        assert "anthropic_extra_headers" in exc_info.value.field_errors

    def test_openai_extra_headers_retain_on_mask(self, workspace, monkeypatch):
        """Saving _MASK for openai_extra_headers retains the stored value."""
        _clear_env(monkeypatch)
        settings_store.save({"openai_extra_headers": '{"Authorization": "Bearer token"}'})
        stored = settings_store.load()
        assert stored.get("openai_extra_headers") == '{"Authorization": "Bearer token"}'

        settings_store.save({"openai_extra_headers": settings_store._MASK})
        stored = settings_store.load()
        assert stored.get("openai_extra_headers") == '{"Authorization": "Bearer token"}'

    def test_anthropic_base_url_plain_str_field(self, workspace, monkeypatch):
        """anthropic_base_url behaves as a plain str field."""
        _clear_env(monkeypatch)
        settings_store.save({"anthropic_base_url": "https://custom.example.com/v1"})
        stored = settings_store.load()
        assert stored.get("anthropic_base_url") == "https://custom.example.com/v1"

        settings_store.save({"anthropic_base_url": "https://other.example.com"})
        stored = settings_store.load()
        assert stored.get("anthropic_base_url") == "https://other.example.com"

    def test_openai_base_url_plain_str_field(self, workspace, monkeypatch):
        """openai_base_url behaves as a plain str field."""
        _clear_env(monkeypatch)
        settings_store.save({"openai_base_url": "https://custom.openai.example.com/v1"})
        stored = settings_store.load()
        assert stored.get("openai_base_url") == "https://custom.openai.example.com/v1"


class TestUpstreamGuardKnobs:
    """The SSRF guard's two operator knobs, reachable from the settings GUI.

    Both are read by ``headroom.proxy.upstream_guard`` straight from the
    environment, so a stored value only has to reach ``os.environ`` at startup.
    """

    def test_registry_fields_match_the_guard_env(self):
        by_key = {f.key: f for f in settings_store.SETTINGS}
        allowed = by_key["allowed_base_urls"]
        assert allowed.env == "HEADROOM_ALLOWED_BASE_URLS"
        assert (allowed.group, allowed.type, allowed.tier) == ("Endpoints", "host-list", "advanced")
        timeout = by_key["upstream_resolve_timeout_s"]
        assert timeout.env == "HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S"
        assert (timeout.group, timeout.type, timeout.tier) == ("Endpoints", "float", "advanced")
        assert timeout.minimum is not None and timeout.minimum > 0

    def test_saved_values_reach_the_guard_env(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        settings_store.save(
            {
                "allowed_base_urls": " api.freepi.ai, https://gw.example.com ",
                "upstream_resolve_timeout_s": 8,
            }
        )
        settings_store.apply_to_environ(settings_store.load())
        assert os.environ["HEADROOM_ALLOWED_BASE_URLS"] == "api.freepi.ai,https://gw.example.com"
        assert os.environ["HEADROOM_UPSTREAM_RESOLVE_TIMEOUT_S"] == "8.0"

    def test_resolve_timeout_out_of_range_rejected(self, workspace):
        with pytest.raises(settings_store.SettingsValidationError) as excinfo:
            settings_store.save({"upstream_resolve_timeout_s": 0})
        assert "upstream_resolve_timeout_s" in excinfo.value.field_errors

    def test_allowlist_rejects_entries_the_guard_would_drop(self, workspace):
        # The guard drops what it cannot parse and still treats a set-but-empty
        # list as an active allowlist, so a malformed entry saved here would deny
        # every client-supplied upstream after the restart that applies it.
        for bad in (
            "https://gateway.example.com:844x",
            "https://user:pass@gateway.example.com",
            "ftp://gateway.example.com",
            "https://gateway.example.com/api",
            "gateway.example.com:notaport",
        ):
            with pytest.raises(settings_store.SettingsValidationError) as excinfo:
                settings_store.save({"allowed_base_urls": bad})
            assert "allowed_base_urls" in excinfo.value.field_errors, bad
        assert settings_store.load() == {}

    def test_rejected_allowlist_keeps_the_last_valid_one(self, workspace):
        settings_store.save({"allowed_base_urls": "https://gateway.example.org:8443"})
        with pytest.raises(settings_store.SettingsValidationError):
            settings_store.save({"allowed_base_urls": "https://gateway.example.org:844x"})
        assert settings_store.load()["allowed_base_urls"] == "https://gateway.example.org:8443"

    def test_allowlist_errors_do_not_echo_the_entry(self, workspace):
        # The message reaches the 422 body, the dashboard, and the warning the
        # loader logs for a value dropped on startup, so a credential-bearing
        # entry must be reported by position alone.
        with pytest.raises(settings_store.SettingsValidationError) as excinfo:
            settings_store.save(
                {
                    "allowed_base_urls": "https://gw.example.org, https://user:s3kr3t@gw.example.org:844x"
                }
            )
        message = excinfo.value.field_errors["allowed_base_urls"]
        assert "s3kr3t" not in message and "user:" not in message
        assert message.startswith("entry 2: ")

    def test_invalid_stored_allowlist_dropped_on_load_without_echoing_it(self, workspace, caplog):
        # A hand-edited or older settings.json can still carry an entry that no
        # longer parses; the loader drops it and logs why, without the entry.
        settings_store.paths.ensure_workspace_dir()
        settings_store.paths.settings_path().write_text(
            '{"allowed_base_urls": "https://user:s3kr3t@gw.example.org:844x"}', encoding="utf-8"
        )
        with caplog.at_level(logging.WARNING):
            assert settings_store.load() == {}
        assert "s3kr3t" not in caplog.text

    def test_allowlist_accepts_hosts_and_origins(self, workspace):
        settings_store.save({"allowed_base_urls": " api.freepi.ai , https://gw.example.com:8443 "})
        assert settings_store.load()["allowed_base_urls"] == (
            "api.freepi.ai,https://gw.example.com:8443"
        )

    def test_seeded_provenance_survives_a_spawned_worker(self, workspace, monkeypatch):
        # ``headroom proxy --workers N`` seeds the saved settings in the parent
        # and uvicorn spawns workers that import this module fresh: the marker in
        # the environment is the only thing that tells them the values are
        # Headroom's own, not operator exports (which would lock every field).
        _clear_env(monkeypatch)
        settings_store.apply_to_environ({"allowed_base_urls": "api.freepi.ai"})
        monkeypatch.setattr(settings_store, "_SEEDED_ENV", {})
        field = next(
            f for f in settings_store.to_schema()["fields"] if f["key"] == "allowed_base_urls"
        )
        assert field["env_override"] is False
        assert field["value"] == "api.freepi.ai"

    def test_pending_clear_is_reported_to_the_ui(self, workspace, monkeypatch):
        # The file no longer holds the key, but the process still runs the value
        # it seeded from the file. Without this flag the UI shows that value as
        # if it were stored, so re-entering it matches the baseline and is never
        # written -- the restart then applies the clear the operator undid.
        _clear_env(monkeypatch)
        settings_store.save({"upstream_resolve_timeout_s": 5})
        settings_store.apply_to_environ(settings_store.load())
        assert self._timeout_field()["pending_clear"] is False

        settings_store.save({"upstream_resolve_timeout_s": None})
        field = self._timeout_field()
        assert field["stored"] is None
        assert field["value"] == 5.0
        assert field["pending_clear"] is True

    def test_never_saved_knob_is_not_a_pending_clear(self, workspace, monkeypatch):
        _clear_env(monkeypatch)
        field = self._timeout_field()
        assert field["stored"] is None
        assert field["pending_clear"] is False

    @staticmethod
    def _timeout_field() -> dict:
        return next(
            f
            for f in settings_store.to_schema()["fields"]
            if f["key"] == "upstream_resolve_timeout_s"
        )

    def test_seed_marker_carries_digests_not_values(self, workspace, monkeypatch):
        # The marker is inherited by every worker and by anything a wrapped
        # process spawns, and seeded values can be credentials, so it must not
        # be a plaintext copy of the settings.
        _clear_env(monkeypatch)
        settings_store.apply_to_environ({"anthropic_extra_headers": '{"Api-Key": "sk-secret"}'})
        marker = os.environ[settings_store.SEEDED_ENV_MARKER]
        assert "sk-secret" not in marker
        assert "ANTHROPIC_TARGET_API_HEADERS" in marker


class TestRegistryDriftAgainstClick:
    """Guards against the registry silently falling behind the real CLI surface.

    Introspects the ``proxy`` Click command's own parameter objects (not a
    regex over the source) so a future contributor who adds a new
    ``@click.option(..., envvar="HEADROOM_...")`` to cli/proxy.py without
    adding a matching SettingField gets a failing test, not a silent gap.
    """

    def test_every_headroom_click_envvar_is_in_the_registry(self):
        from headroom.cli.proxy import proxy

        click_envvars = {
            param.envvar
            for param in proxy.params
            if isinstance(getattr(param, "envvar", None), str)
            and param.envvar.startswith("HEADROOM_")
        }
        registry_envvars = {field.env for field in settings_store.SETTINGS}
        # HEADROOM_PRESET is chosen at launch (environment or --preset), not in
        # the dashboard: switching away from provider-zdr there would loosen
        # retention that the preset exists to enforce.
        environment_only = {"HEADROOM_PRESET"}
        missing = click_envvars - registry_envvars - environment_only
        assert not missing, (
            f"New HEADROOM_* Click option(s) not covered by settings_store.SETTINGS: "
            f"{sorted(missing)}. Add a SettingField for each, or document why it's "
            "deliberately excluded (e.g. a secret)."
        )

    def test_memory_backend_registry_matches_click_option(self):
        field = next(
            field for field in settings_store.SETTINGS if field.env == "HEADROOM_MEMORY_BACKEND"
        )

        assert field.key == "memory_backend"
        assert field.default == "local"
        assert field.choices == ("local", "qdrant-neo4j")
