"""Tests for compressor selection (swap-OUT built-ins) + registry inventory.

Covers the two behavior-safe halves of the router/registry integration:

  1. Selection surface: ``ProxyConfig.compressors`` mapped onto the router's
     ``enable_*`` flags at the proxy seam (``_apply_compressor_selection``).
     Default (``None``) must leave every flag at its dataclass default so the
     request path is byte-identical to today.
  2. Registry inventory: ``ContentRouter`` builds a ``CompressorRegistry`` with a
     metadata-only entry for every built-in plus opt-in entry-point discovery,
     without changing dispatch.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest

from headroom.proxy.models import ProxyConfig
from headroom.proxy.server import (
    BUILTIN_COMPRESSOR_FLAGS,
    _apply_compressor_selection,
    _external_compressor_selection,
)
from headroom.transforms import compressor_registry as cr_module
from headroom.transforms.compressor_registry import (
    CompressInput,
    CompressorDescriptor,
    CompressOutput,
)
from headroom.transforms.content_router import (
    _BUILTIN_COMPRESSOR_DESCRIPTORS,
    ContentRouter,
    ContentRouterConfig,
    _build_compressor_registry,
)

# The recognized built-in selection names.
_BUILTIN_NAMES = {
    "smart_crusher",
    "kompress",
    "code_aware",
    "search",
    "log",
    "tabular",
    "config",
    "html",
    "image",
    "lite",
}


def _enable_flags(config: ContentRouterConfig) -> dict[str, bool]:
    return {flag: getattr(config, flag) for flag in BUILTIN_COMPRESSOR_FLAGS.values()}


class _FakeCompressorEntry:
    """Entry-point double recording loads/instantiations and exposing a descriptor."""

    def __init__(self, name: str, descriptor_name: str, loads: list[str], inits: list[str]) -> None:
        self.name = name
        self._descriptor_name = descriptor_name
        self._loads = loads
        self._inits = inits

    def load(self) -> object:
        self._loads.append(self.name)
        descriptor_name = self._descriptor_name
        inits = self._inits

        class _External:
            def __init__(self) -> None:
                inits.append(descriptor_name)

            @property
            def descriptor(self) -> CompressorDescriptor:
                return CompressorDescriptor(
                    name=descriptor_name,
                    content_types=["text/plain"],
                    lossless=True,
                    cost_tier="fast",
                    recoverable=False,
                )

        return _External


def _patch_compressor_entries(
    monkeypatch: pytest.MonkeyPatch, entries: list[_FakeCompressorEntry]
) -> None:
    def _fake_entry_points(*, group: str) -> list[_FakeCompressorEntry]:
        assert group == cr_module.ENTRY_POINT_GROUP
        return entries

    monkeypatch.setattr(cr_module.importlib.metadata, "entry_points", _fake_entry_points)


def _router_config_for_selection(compressors: set[str]) -> ContentRouterConfig:
    router_config = ContentRouterConfig(enable_kompress=False)
    _apply_compressor_selection(router_config, compressors)
    router_config.active_external_compressors = _external_compressor_selection(compressors)
    return router_config


# ─────────────────────────── selection mapping ───────────────────────────────


def test_flag_map_covers_the_recognized_names() -> None:
    assert set(BUILTIN_COMPRESSOR_FLAGS) == _BUILTIN_NAMES


def test_flag_map_targets_real_config_fields() -> None:
    fields = {f.name for f in dataclasses.fields(ContentRouterConfig)}
    for flag in BUILTIN_COMPRESSOR_FLAGS.values():
        assert flag in fields, f"{flag} is not a ContentRouterConfig field"


def test_none_selection_is_a_noop_byte_identical_defaults() -> None:
    """Default (no --compressor) must leave every enable_* at its default."""
    baseline = _enable_flags(ContentRouterConfig())
    config = ContentRouterConfig()
    _apply_compressor_selection(config, None)
    assert _enable_flags(config) == baseline


def test_empty_selection_is_a_noop() -> None:
    baseline = _enable_flags(ContentRouterConfig())
    config = ContentRouterConfig()
    _apply_compressor_selection(config, set())
    assert _enable_flags(config) == baseline


def test_whitespace_only_selection_is_a_noop() -> None:
    baseline = _enable_flags(ContentRouterConfig())
    config = ContentRouterConfig()
    _apply_compressor_selection(config, {"", "  "})
    assert _enable_flags(config) == baseline


def test_single_selection_enables_only_that_builtin() -> None:
    config = ContentRouterConfig()
    _apply_compressor_selection(config, {"kompress"})
    flags = _enable_flags(config)
    assert flags["enable_kompress"] is True
    for name, flag in BUILTIN_COMPRESSOR_FLAGS.items():
        if name != "kompress":
            assert flags[flag] is False, f"{flag} should be disabled"


def test_multi_selection_enables_exactly_those() -> None:
    config = ContentRouterConfig()
    _apply_compressor_selection(config, {"smart_crusher", "log"})
    flags = _enable_flags(config)
    enabled = {name for name, flag in BUILTIN_COMPRESSOR_FLAGS.items() if flags[flag]}
    assert enabled == {"smart_crusher", "log"}


def test_selecting_code_aware_enables_it_even_though_it_defaults_off() -> None:
    # enable_code_aware defaults to False; an explicit selection turns it on.
    config = ContentRouterConfig()
    assert config.enable_code_aware is False
    _apply_compressor_selection(config, {"code_aware"})
    assert config.enable_code_aware is True


def test_wildcard_enables_all_builtins() -> None:
    config = ContentRouterConfig()
    _apply_compressor_selection(config, {"*"})
    assert all(_enable_flags(config).values())


def test_selection_strips_whitespace() -> None:
    config = ContentRouterConfig()
    _apply_compressor_selection(config, {" kompress ", " search"})
    flags = _enable_flags(config)
    enabled = {name for name, flag in BUILTIN_COMPRESSOR_FLAGS.items() if flags[flag]}
    assert enabled == {"kompress", "search"}


def test_only_external_name_disables_all_builtins() -> None:
    # Selecting only a non-builtin (an external/registry name) disables every
    # recognized built-in — the opt-in "exactly these" contract.
    config = ContentRouterConfig()
    _apply_compressor_selection(config, {"my_external_compressor"})
    assert not any(_enable_flags(config).values())


def test_unrecognized_names_are_ignored_but_recognized_still_apply() -> None:
    config = ContentRouterConfig()
    _apply_compressor_selection(config, {"kompress", "does_not_exist"})
    flags = _enable_flags(config)
    assert flags["enable_kompress"] is True
    # No crash / no spurious flag creation for the unknown name.


# ────────────────── unmatched-name warning (#2384, no behavior change) ────────


def test_only_unmatched_selection_warns_that_builtins_are_disabled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A typo'd selection must be diagnosable from the startup log."""
    config = ContentRouterConfig()
    with caplog.at_level(logging.WARNING, logger="headroom.proxy"):
        _apply_compressor_selection(config, {"smart_krusher"})
    # Behavior is unchanged — the opt-in "exactly these" contract still holds.
    assert not any(_enable_flags(config).values())
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "smart_krusher" in text
    assert "disabled" in text.lower()
    assert "smart_crusher" in text  # valid names listed for the typo case


def test_mixed_selection_warns_only_about_unmatched_names(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = ContentRouterConfig()
    with caplog.at_level(logging.WARNING, logger="headroom.proxy"):
        _apply_compressor_selection(config, {"kompress", "does_not_exist"})
    assert _enable_flags(config)["enable_kompress"] is True
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "does_not_exist" in text
    assert "disabled" not in text.lower()  # built-ins were not all turned off


def test_matched_selection_emits_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    for selection in ({"kompress"}, {"*"}):
        config = ContentRouterConfig()
        with caplog.at_level(logging.WARNING, logger="headroom.proxy"):
            _apply_compressor_selection(config, selection)
    assert not caplog.records


# ─────────────────────────── ProxyConfig field ───────────────────────────────


def test_proxyconfig_compressors_defaults_to_none() -> None:
    assert ProxyConfig().compressors is None


def test_proxyconfig_accepts_compressor_set() -> None:
    config = ProxyConfig(compressors={"kompress", "smart_crusher"})
    assert config.compressors == {"kompress", "smart_crusher"}


# ─────────────────────────── registry inventory ──────────────────────────────


def test_builtin_descriptors_cover_the_recognized_names() -> None:
    names = {d.name for d in _BUILTIN_COMPRESSOR_DESCRIPTORS}
    assert names == _BUILTIN_NAMES


def test_builtin_descriptor_names_match_selection_flag_map() -> None:
    names = {d.name for d in _BUILTIN_COMPRESSOR_DESCRIPTORS}
    assert names == set(BUILTIN_COMPRESSOR_FLAGS)


def test_builtin_descriptors_have_valid_cost_tiers() -> None:
    for d in _BUILTIN_COMPRESSOR_DESCRIPTORS:
        assert d.cost_tier in cr_module.COST_TIERS


def test_build_registry_registers_all_builtins() -> None:
    registry = _build_compressor_registry()
    assert set(registry.names()) >= _BUILTIN_NAMES


def test_content_router_exposes_populated_registry() -> None:
    router = ContentRouter(ContentRouterConfig())
    assert set(router.compressor_registry.names()) >= _BUILTIN_NAMES


def test_registry_inventory_does_not_enable_selection() -> None:
    # Inventory is metadata only: with no selection resolved, nothing is active.
    registry = _build_compressor_registry()
    assert registry.active(None) == []


def test_builtin_entry_compress_delegates_via_router() -> None:
    # The built-in entries now expose a WORKING (non-raising) compress that
    # delegates to the router's own dispatch path. kompress with ML disabled is a
    # passthrough (no model load), proving the entry runs without raising.
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    entry = router.compressor_registry.get("kompress")
    assert entry is not None
    out = entry.compress(CompressInput(content="hello world", content_type="text/plain"))
    assert isinstance(out, CompressOutput)
    assert out.content == "hello world"  # ML disabled → passthrough, never raises


def test_builtin_entry_without_router_is_inert_passthrough() -> None:
    # A registry built with no bound router (module-level inventory use) has
    # nothing to delegate to, so compress is an inert passthrough — still working
    # (non-raising), never a fabricated result.
    registry = _build_compressor_registry()
    entry = registry.get("kompress")
    assert entry is not None
    out = entry.compress(CompressInput(content="x", content_type="text/plain"))
    assert isinstance(out, CompressOutput)
    assert out.content == "x"


def test_discovery_merges_external_compressor(monkeypatch: pytest.MonkeyPatch) -> None:
    """A discovered `headroom.compressor` entry point joins the built-in inventory."""

    class _FakeExternal:
        @property
        def descriptor(self) -> CompressorDescriptor:
            return CompressorDescriptor(
                name="fake_external",
                content_types=["text/plain"],
                lossless=True,
                cost_tier="fast",
                recoverable=False,
            )

        def compress(self, inp: CompressInput) -> CompressOutput:
            return CompressOutput(
                content=inp.content,
                tokens_before=1,
                tokens_after=1,
                lossless=True,
            )

    class _FakeEntry:
        name = "fake_external"

        def load(self) -> type[_FakeExternal]:
            return _FakeExternal

    def _fake_entry_points(*, group: str) -> list[_FakeEntry]:
        assert group == cr_module.ENTRY_POINT_GROUP
        return [_FakeEntry()]

    monkeypatch.setattr(cr_module.importlib.metadata, "entry_points", _fake_entry_points)

    registry = _build_compressor_registry(external_compressors={"fake_external"})
    assert "fake_external" in registry.names()
    assert set(registry.names()) >= _BUILTIN_NAMES
    # The external one is selectable/active; built-ins are inventory-only.
    active = registry.active({"fake_external"})
    assert [c.descriptor.name for c in active] == ["fake_external"]


def test_router_construction_never_loads_unselected_compressor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only selected compressor names are imported and instantiated (A3-2)."""
    loads: list[str] = []
    inits: list[str] = []

    class _SelectedExternal:
        def __init__(self) -> None:
            inits.append("selected_ext")

        @property
        def descriptor(self) -> CompressorDescriptor:
            return CompressorDescriptor(
                name="selected_ext",
                content_types=["text/plain"],
                lossless=True,
                cost_tier="fast",
                recoverable=False,
            )

        def compress(self, inp: CompressInput) -> CompressOutput:
            return CompressOutput(
                content=inp.content,
                tokens_before=1,
                tokens_after=1,
                lossless=True,
            )

    class _UnselectedExternal:
        def __init__(self) -> None:
            inits.append("unselected_ext")
            raise AssertionError("unselected compressor must never be instantiated")

    class _FakeEntry:
        def __init__(self, name: str, value: object) -> None:
            self.name = name
            self._value = value

        def load(self) -> object:
            loads.append(self.name)
            return self._value

    entries = [
        _FakeEntry("selected_ext", _SelectedExternal),
        _FakeEntry("unselected_ext", _UnselectedExternal),
    ]

    def _fake_entry_points(*, group: str) -> list[_FakeEntry]:
        assert group == cr_module.ENTRY_POINT_GROUP
        return entries

    monkeypatch.setattr(cr_module.importlib.metadata, "entry_points", _fake_entry_points)

    default_router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    assert loads == []
    assert inits == []
    assert set(default_router.compressor_registry.names()) == _BUILTIN_NAMES
    assert default_router._active_external_compressors == []

    selected_router = ContentRouter(
        ContentRouterConfig(enable_kompress=False, active_external_compressors=["selected_ext"])
    )
    assert loads == ["selected_ext"]
    assert inits == ["selected_ext"]
    assert "selected_ext" in selected_router.compressor_registry.names()
    assert [c.descriptor.name for c in selected_router._active_external_compressors] == [
        "selected_ext"
    ]


def test_router_activates_external_selected_by_entry_point_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selection uses the entry-point name the CLI documents; descriptor.name may differ."""

    class _RenamedExternal:
        @property
        def descriptor(self) -> CompressorDescriptor:
            return CompressorDescriptor(
                name="plugin_descriptor",
                content_types=["text/plain"],
                lossless=True,
                cost_tier="fast",
                recoverable=False,
            )

    loads: list[str] = []

    class _FakeEntry:
        name = "plugin_alias"

        def load(self) -> object:
            loads.append(self.name)
            return _RenamedExternal

    def _fake_entry_points(*, group: str) -> list[_FakeEntry]:
        assert group == cr_module.ENTRY_POINT_GROUP
        return [_FakeEntry()]

    monkeypatch.setattr(cr_module.importlib.metadata, "entry_points", _fake_entry_points)

    router = ContentRouter(
        ContentRouterConfig(enable_kompress=False, active_external_compressors=["plugin_alias"])
    )

    assert loads == ["plugin_alias"]
    assert "plugin_descriptor" in router.compressor_registry.names()
    assert [c.descriptor.name for c in router._active_external_compressors] == ["plugin_descriptor"]


def test_router_warns_when_external_selected_by_descriptor_name(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Selecting a plugin descriptor name instead of entry-point name is diagnosed."""
    loads: list[str] = []

    class _External:
        @property
        def descriptor(self) -> CompressorDescriptor:
            return CompressorDescriptor(
                name="plugin_descriptor",
                content_types=["text/plain"],
                lossless=True,
                cost_tier="fast",
                recoverable=False,
            )

    class _FakeEntry:
        name = "plugin_alias"

        def load(self) -> object:
            loads.append(self.name)
            return _External

    def _fake_entry_points(*, group: str) -> list[_FakeEntry]:
        assert group == cr_module.ENTRY_POINT_GROUP
        return [_FakeEntry()]

    monkeypatch.setattr(cr_module.importlib.metadata, "entry_points", _fake_entry_points)

    with caplog.at_level(logging.WARNING, logger=cr_module.log.name):
        router = ContentRouter(
            ContentRouterConfig(
                enable_kompress=False, active_external_compressors=["plugin_descriptor"]
            )
        )

    assert loads == []
    assert router._active_external_compressors == []
    assert "plugin_descriptor" in caplog.text
    assert "selected by their headroom.compressor entry-point name" in caplog.text
    assert "available entry points: plugin_alias" in caplog.text


def test_legacy_bare_compressor_name_does_not_swap_in_same_named_entry_point(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Legacy descriptor value 'compact' must not load a different plugin B."""
    loads: list[str] = []
    inits: list[str] = []
    _patch_compressor_entries(
        monkeypatch,
        [
            _FakeCompressorEntry("acme_logs", "compact", loads, inits),  # plugin A
            _FakeCompressorEntry("compact", "other_logs", loads, inits),  # plugin B
        ],
    )

    with caplog.at_level(logging.WARNING, logger="headroom.proxy"):
        router = ContentRouter(_router_config_for_selection({"compact"}))

    assert loads == []
    assert inits == []
    assert router._active_external_compressors == []
    assert "compact" in caplog.text
    assert "entrypoint:<entry-point-name>" in caplog.text
    assert "available entry points: acme_logs, compact" in caplog.text


def test_entrypoint_prefix_selects_explicit_plugin_without_swapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []
    inits: list[str] = []
    _patch_compressor_entries(
        monkeypatch,
        [
            _FakeCompressorEntry("acme_logs", "compact", loads, inits),  # plugin A
            _FakeCompressorEntry("compact", "other_logs", loads, inits),  # plugin B
        ],
    )

    router_b = ContentRouter(_router_config_for_selection({"entrypoint:compact"}))
    assert loads == ["compact"]
    assert inits == ["other_logs"]
    assert [c.descriptor.name for c in router_b._active_external_compressors] == ["other_logs"]
    assert not any(_enable_flags(router_b.config).values())

    loads.clear()
    inits.clear()
    router_a = ContentRouter(_router_config_for_selection({"entrypoint:acme_logs"}))
    assert loads == ["acme_logs"]
    assert inits == ["compact"]
    assert [c.descriptor.name for c in router_a._active_external_compressors] == ["compact"]
    assert not any(_enable_flags(router_a.config).values())


def test_builtin_log_name_does_not_import_external_entry_point_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain 'log' selects only the built-in; entrypoint:log selects only the external."""
    loads: list[str] = []
    inits: list[str] = []
    _patch_compressor_entries(
        monkeypatch,
        [_FakeCompressorEntry("log", "external_log_descriptor", loads, inits)],
    )

    builtin_config = _router_config_for_selection({"log"})
    builtin_router = ContentRouter(builtin_config)

    assert loads == []
    assert inits == []
    assert builtin_config.enable_log_compressor is True
    enabled_builtins = {
        name for name, flag in BUILTIN_COMPRESSOR_FLAGS.items() if getattr(builtin_config, flag)
    }
    assert enabled_builtins == {"log"}
    assert builtin_router._active_external_compressors == []

    loads.clear()
    inits.clear()
    external_config = _router_config_for_selection({"entrypoint:log"})
    external_router = ContentRouter(external_config)

    assert loads == ["log"]
    assert inits == ["external_log_descriptor"]
    assert not any(_enable_flags(external_config).values())
    assert [c.descriptor.name for c in external_router._active_external_compressors] == [
        "external_log_descriptor"
    ]


def test_entrypoint_wildcard_is_rejected_while_plain_wildcard_still_loads_all(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """entrypoint:* must not act as the all-plugins wildcard (Devin)."""
    loads: list[str] = []
    inits: list[str] = []
    _patch_compressor_entries(
        monkeypatch,
        [
            _FakeCompressorEntry("acme_logs", "compact", loads, inits),
            _FakeCompressorEntry("compact", "other_logs", loads, inits),
        ],
    )

    with caplog.at_level(logging.WARNING, logger="headroom.proxy"):
        rejected_router = ContentRouter(_router_config_for_selection({"entrypoint:*"}))

    assert loads == []
    assert inits == []
    assert rejected_router._active_external_compressors == []
    assert "entrypoint:*" in caplog.text
    assert "'*' is the wildcard" in caplog.text
    assert "requires a concrete entry-point name" in caplog.text

    plain_config = _router_config_for_selection({"*"})
    plain_router = ContentRouter(plain_config)
    assert loads == ["acme_logs", "compact"]
    assert inits == ["compact", "other_logs"]
    assert all(_enable_flags(plain_config).values())
    assert [c.descriptor.name for c in plain_router._active_external_compressors] == [
        "compact",
        "other_logs",
    ]


def test_router_construction_is_unchanged_by_default_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Even if discovery raises, the router still constructs with an empty-but-
    # present registry (fail-open) — never breaking the request path.
    def _boom(*, group: str) -> list[object]:
        raise RuntimeError("discovery blew up")

    monkeypatch.setattr(cr_module.importlib.metadata, "entry_points", _boom)
    router = ContentRouter(
        ContentRouterConfig(enable_kompress=False, active_external_compressors=["*"])
    )
    # discover() itself is fail-open, so built-ins are still registered.
    assert set(router.compressor_registry.names()) >= _BUILTIN_NAMES


# ─────────────────────────── Kompress-lite ───────────────────────────────────


@pytest.mark.parametrize(
    ("compressors", "lite", "cut"),
    [
        (None, "1", True),
        ({"lite"}, "1", True),
        ({"smart_crusher"}, "1", False),
        ({"lite"}, None, False),
    ],
    ids=["default", "lite-selected", "lite-not-selected", "lite-off"],
)
def test_compressor_selection_limits_lite_on_v1_compress(compressors, lite, cut, monkeypatch):
    """`--compressor smart_crusher` must leave Lite out, also in the router
    `/v1/compress` derives from the proxy's own."""
    from fastapi.testclient import TestClient

    from headroom.proxy.server import create_app

    if lite is not None:
        monkeypatch.setenv("HEADROOM_LITE", lite)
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
    from headroom.exceptions import ConfigurationError

    monkeypatch.setenv("HEADROOM_LITE", "1")
    monkeypatch.setenv("HEADROOM_LITE_RULES", "/missing.yaml")

    # What `--compressor smart_crusher` builds, with the proxy's disk cache on.
    ContentRouter(ContentRouterConfig(enable_lite=False, result_cache_disk=True))
    with pytest.raises(ConfigurationError, match="missing.yaml"):
        ContentRouter(ContentRouterConfig(result_cache_disk=True))
