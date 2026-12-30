"""A plugin allowlist given as one string names one plugin, never its letters."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from typing import Any

import pytest

from headroom import pipeline
from headroom.proxy import extensions
from headroom.proxy.server import _apply_compressor_selection, _external_compressor_selection
from headroom.testing import Headroom
from headroom.transforms.compressor_registry import CompressorDescriptor, CompressorRegistry
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

# Every letter of the names below is an installed plugin too, as is "*"'s bait.
_NAMES = ["a", "acme", "g", "l", "log2", "o"]


class _Plugin:
    """Usable as a proxy extension, a pipeline extension and a compressor."""

    def __init__(self, name: str) -> None:
        self.descriptor = CompressorDescriptor(
            name=name,
            content_types=["text/plain"],
            lossless=True,
            cost_tier="fast",
            recoverable=False,
        )

    def __call__(self, app: Any, config: Any) -> None:
        pass

    def on_pipeline_event(self, event: Any) -> None:
        return None

    def compress(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("discovery must not compress")


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    loaded: list[str] = []

    class EntryPoint:
        def __init__(self, name: str) -> None:
            self.name = name

        def load(self) -> _Plugin:
            loaded.append(self.name)
            return _Plugin(self.name)

    groups = {
        "headroom.proxy_extension",
        "headroom.pipeline_extension",
        "headroom.compressor",
    }
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group=None: [EntryPoint(name) for name in _NAMES] if group in groups else [],
    )
    return loaded


def _router(names: Any) -> None:
    ContentRouter(ContentRouterConfig(active_external_compressors=names))


_DISCOVER: list[Any] = [
    pytest.param(lambda names: list(extensions.discover(names)), id="proxy-discover"),
    pytest.param(
        lambda names: extensions.install_all(object(), object(), enabled=names), id="proxy-install"
    ),
    pytest.param(pipeline.discover_pipeline_extensions, id="pipeline"),
    pytest.param(lambda names: CompressorRegistry().discover(names), id="compressor"),
    pytest.param(_router, id="router"),
]


@pytest.mark.parametrize("discover", _DISCOVER)
@pytest.mark.parametrize(
    "names,expected",
    [
        ("acme", ["acme"]),
        (" acme ", ["acme"]),
        ("log", []),
        ("a*", []),
        ("*", _NAMES),
        ("", []),
        ("  ", []),
        (["", " ", " acme "], ["acme"]),
    ],
)
def test_scalar_selection_loads_only_the_full_name(
    loads: list[str], discover: Callable[[Any], Any], names: Any, expected: list[str]
) -> None:
    discover(names)

    assert loads == expected


def test_registry_select_treats_a_string_as_one_name(loads: list[str]) -> None:
    registry = CompressorRegistry()
    registry.discover("*")

    assert registry.select("acme") == {"acme"}  # type: ignore[arg-type]
    assert registry.select("log") == set()  # type: ignore[arg-type]
    assert registry.select("*") == set(_NAMES)  # type: ignore[arg-type]


def test_proxy_compressor_selection_treats_a_string_as_one_name(loads: list[str]) -> None:
    config = ContentRouterConfig()
    _apply_compressor_selection(config, "log")  # type: ignore[arg-type]

    assert config.enable_log_compressor is True
    assert config.enable_kompress is False
    assert _external_compressor_selection("entrypoint:acme") == ["acme"]  # type: ignore[arg-type]
    assert _external_compressor_selection("a*") is None  # type: ignore[arg-type]
    assert _external_compressor_selection("*") == ["*"]  # type: ignore[arg-type]


def test_harness_compressors_string_is_one_name() -> None:
    headroom = Headroom().with_compression(compressors="log")

    assert headroom._proxy_config.compressors == {"log"}
