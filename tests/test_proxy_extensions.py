from __future__ import annotations

import logging
from typing import Any

import pytest

from headroom.proxy import extensions


def test_install_all_skips_failed_extension_and_continues(
    caplog,
    capsys,
    monkeypatch,
) -> None:
    calls: list[str] = []

    def good(app: Any, config: Any) -> None:
        calls.append("good")

    def bad(app: Any, config: Any) -> None:
        calls.append("bad")
        raise RuntimeError("missing optional dependency")

    monkeypatch.setattr(
        extensions,
        "discover",
        lambda enabled=None: iter([("bad_ext", bad), ("good_ext", good)]),
    )

    with caplog.at_level(logging.WARNING, logger=extensions.log.name):
        installed = extensions.install_all(object(), object(), enabled=["bad_ext", "good_ext"])

    assert installed == ["good_ext"]
    assert calls == ["bad", "good"]
    assert "bad_ext" in capsys.readouterr().err
    assert "failed to install and was skipped" in caplog.text
    assert "proxy extensions skipped due to install errors: bad_ext" in caplog.text


def test_install_all_warns_for_missing_requested_extension(caplog, monkeypatch) -> None:
    loads: list[str] = []

    def installed_ext(app: Any, config: Any) -> None:
        pass

    _patch_entry_points(monkeypatch, [_FakeEntryPoint("installed_ext", installed_ext, loads)])

    with caplog.at_level(logging.WARNING, logger=extensions.log.name):
        installed = extensions.install_all(object(), object(), enabled=["missing_ext"])

    assert installed == []
    assert (
        "proxy extensions requested but not found: missing_ext (available: installed_ext)"
        in caplog.text
    )
    assert loads == []


def test_install_all_aborts_startup_when_fail_closed_extension_fails(
    monkeypatch,
) -> None:
    """A ``fail_closed`` extension's failure must stop startup, not be skipped.

    Skipping an extension that mints the upstream credential would leave the
    proxy serving with the client's own ``Authorization`` relayed upstream
    (issue #4737). Every other extension keeps the skip-and-continue default,
    including the ones installed before the failing one.
    """

    def auth_ext(app: Any, config: Any) -> None:
        raise RuntimeError("headroom-oauth2 misconfigured: token_url must be https")

    auth_ext.fail_closed = True  # type: ignore[attr-defined]

    def good(app: Any, config: Any) -> None:
        raise AssertionError("must not install extensions after a fatal one")

    monkeypatch.setattr(
        extensions,
        "discover",
        lambda enabled=None: iter([("oauth2", auth_ext), ("good_ext", good)]),
    )

    with pytest.raises(RuntimeError) as excinfo:
        extensions.install_all(object(), object(), enabled=["oauth2", "good_ext"])

    assert "'oauth2'" in str(excinfo.value)
    assert "fail_closed" in str(excinfo.value)
    # The plugin's own message survives as the cause, so the operator sees why.
    assert "token_url must be https" in str(excinfo.value.__cause__)


def test_install_all_skips_fail_closed_extension_when_it_succeeds(
    monkeypatch,
) -> None:
    """The marker only changes the failure path — a healthy install is unaffected."""
    calls: list[str] = []

    def auth_ext(app: Any, config: Any) -> None:
        calls.append("auth")

    auth_ext.fail_closed = True  # type: ignore[attr-defined]
    monkeypatch.setattr(extensions, "discover", lambda enabled=None: iter([("oauth2", auth_ext)]))

    assert extensions.install_all(object(), object(), enabled=["oauth2"]) == ["oauth2"]
    assert calls == ["auth"]


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _discover_warnings(monkeypatch, entry_points: Any) -> list[str]:
    monkeypatch.setattr(extensions.importlib.metadata, "entry_points", entry_points)
    capture = _Capture()
    extensions.log.addHandler(capture)
    try:
        assert list(extensions.discover()) == []
    finally:
        extensions.log.removeHandler(capture)
    return [r.getMessage() for r in capture.records if r.levelno == logging.WARNING]


def test_discover_warns_when_entry_point_enumeration_fails(monkeypatch) -> None:
    """This drops every extension, so it must not hide at DEBUG."""

    def broken(**_: Any) -> Any:
        raise RuntimeError("corrupt dist-info")

    warnings = _discover_warnings(monkeypatch, broken)

    assert len(warnings) == 1
    assert "no proxy extensions will be installed" in warnings[0]
    assert "RuntimeError" in warnings[0]
    assert "corrupt dist-info" not in warnings[0]  # detail stays at DEBUG


def test_discover_is_quiet_when_nothing_is_installed(monkeypatch) -> None:
    assert _discover_warnings(monkeypatch, lambda **_: []) == []


def test_a_skipped_extension_leaves_no_steering_registrations(monkeypatch) -> None:
    from headroom.proxy import output_shaper
    from headroom.proxy.output_savings import register_modelled_factors
    from headroom.proxy.output_verbosity_policy import register_verbosity_text

    core = output_shaper.steering_registry_snapshot()

    def install(app: Any, config: Any) -> None:
        output_shaper.register_default_verbosity_level(4)
        register_verbosity_text(4, "extension text")
        register_modelled_factors(4, 0.2, 0.5)
        raise RuntimeError("licence check failed")

    monkeypatch.setattr(extensions, "discover", lambda enabled=None: iter([("steer", install)]))
    try:
        assert extensions.install_all(object(), object(), enabled=["steer"]) == []
        assert output_shaper.steering_registry_snapshot() == core
    finally:
        output_shaper.restore_steering_registry(core)


class _FakeEntryPoint:
    """Stand-in for ``importlib.metadata.EntryPoint`` used in opt-in tests."""

    def __init__(self, name: str, value: Any, loads: list[str]) -> None:
        self.name = name
        self._value = value
        self._loads = loads

    def load(self) -> Any:
        self._loads.append(self.name)
        if isinstance(self._value, Exception):
            raise self._value
        return self._value


def _patch_entry_points(monkeypatch, entries: list[_FakeEntryPoint]) -> None:
    monkeypatch.setattr(
        extensions.importlib.metadata,
        "entry_points",
        lambda **_: entries,
    )
    monkeypatch.delenv(extensions.ENV_VAR, raising=False)


def test_install_all_does_not_load_disabled_extensions(monkeypatch) -> None:
    """Merely installing a package with an entry point must not import it (A3-1)."""
    loads: list[str] = []
    calls: list[str] = []

    def install(app: Any, config: Any) -> None:
        calls.append("install")

    entries = [
        _FakeEntryPoint("enabled_ext", install, loads),
        _FakeEntryPoint("disabled_ext", AssertionError("disabled extension imported"), loads),
    ]
    _patch_entry_points(monkeypatch, entries)

    assert extensions.install_all(object(), object(), enabled=[]) == []
    assert extensions.install_all(object(), object()) == []
    assert loads == []
    assert calls == []


def test_install_all_only_loads_enabled_entry_points(monkeypatch) -> None:
    loads: list[str] = []
    calls: list[str] = []

    def enabled_install(app: Any, config: Any) -> None:
        calls.append("enabled")

    entries = [
        _FakeEntryPoint("enabled_ext", enabled_install, loads),
        _FakeEntryPoint("disabled_ext", AssertionError("disabled extension imported"), loads),
    ]
    _patch_entry_points(monkeypatch, entries)

    installed = extensions.install_all(object(), object(), enabled=["enabled_ext"])

    assert installed == ["enabled_ext"]
    assert loads == ["enabled_ext"]
    assert calls == ["enabled"]


def test_install_all_wildcard_loads_and_installs_every_extension(monkeypatch) -> None:
    loads: list[str] = []
    calls: list[str] = []

    def make_install(name: str) -> Any:
        def install(app: Any, config: Any) -> None:
            calls.append(name)

        return install

    entries = [
        _FakeEntryPoint("ext_a", make_install("ext_a"), loads),
        _FakeEntryPoint("ext_b", make_install("ext_b"), loads),
    ]
    _patch_entry_points(monkeypatch, entries)

    installed = extensions.install_all(object(), object(), enabled=["*"])

    assert installed == ["ext_a", "ext_b"]
    assert loads == ["ext_a", "ext_b"]
    assert calls == ["ext_a", "ext_b"]


def test_discover_only_loads_enabled_entry_points(monkeypatch) -> None:
    loads: list[str] = []

    def install(app: Any, config: Any) -> None:
        pass

    entries = [
        _FakeEntryPoint("chosen", install, loads),
        _FakeEntryPoint("ignored", AssertionError("ignored extension imported"), loads),
    ]
    _patch_entry_points(monkeypatch, entries)

    assert list(extensions.discover()) == []
    assert list(extensions.discover(["chosen"])) == [("chosen", install)]
    assert loads == ["chosen"]


def test_available_names_reads_metadata_without_importing(monkeypatch) -> None:
    loads: list[str] = []
    entries = [
        _FakeEntryPoint("b_ext", AssertionError("must not load"), loads),
        _FakeEntryPoint("a_ext", AssertionError("must not load"), loads),
    ]
    _patch_entry_points(monkeypatch, entries)

    assert extensions.available_names() == ["a_ext", "b_ext"]
    assert loads == []


def test_install_all_distinguishes_load_failure_from_not_found(caplog, monkeypatch) -> None:
    loads: list[str] = []
    entries = [
        _FakeEntryPoint("broken_ext", RuntimeError("boom"), loads),
        _FakeEntryPoint("installed_ext", lambda app, config: None, loads),
    ]
    _patch_entry_points(monkeypatch, entries)

    with caplog.at_level(logging.WARNING, logger=extensions.log.name):
        installed = extensions.install_all(
            object(), object(), enabled=["broken_ext", "missing_ext"]
        )

    assert installed == []
    assert loads == ["broken_ext"]
    assert (
        "proxy extensions requested but not found: missing_ext "
        "(available: broken_ext,installed_ext)" in caplog.text
    )
    assert "proxy extensions requested but failed to load: broken_ext" in caplog.text
    assert "not found: broken_ext" not in caplog.text
    assert "failed to load: missing_ext" not in caplog.text


def test_env_var_drives_discover_and_install_all_selection(monkeypatch) -> None:
    loads: list[str] = []
    calls: list[str] = []

    def enabled_install(app: Any, config: Any) -> None:
        calls.append("enabled")

    entries = [
        _FakeEntryPoint("enabled_ext", enabled_install, loads),
        _FakeEntryPoint("disabled_ext", AssertionError("disabled extension imported"), loads),
    ]
    _patch_entry_points(monkeypatch, entries)
    monkeypatch.setenv(extensions.ENV_VAR, " enabled_ext , ")

    assert list(extensions.discover()) == [("enabled_ext", enabled_install)]
    assert loads == ["enabled_ext"]

    loads.clear()
    assert extensions.install_all(object(), object()) == ["enabled_ext"]
    assert loads == ["enabled_ext"]
    assert calls == ["enabled"]


def test_env_var_wildcard_enables_every_extension(monkeypatch) -> None:
    loads: list[str] = []
    calls: list[str] = []

    def make_install(name: str) -> Any:
        def install(app: Any, config: Any) -> None:
            calls.append(name)

        return install

    entries = [
        _FakeEntryPoint("ext_a", make_install("ext_a"), loads),
        _FakeEntryPoint("ext_b", make_install("ext_b"), loads),
    ]
    _patch_entry_points(monkeypatch, entries)
    monkeypatch.setenv(extensions.ENV_VAR, "*")

    assert [name for name, _ in extensions.discover()] == ["ext_a", "ext_b"]
    assert loads == ["ext_a", "ext_b"]
    assert extensions.install_all(object(), object()) == ["ext_a", "ext_b"]
    assert calls == ["ext_a", "ext_b"]
