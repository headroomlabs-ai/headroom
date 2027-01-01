"""HeadroomBundle must only hand Strands MCP commands it resolved itself."""

from __future__ import annotations

import pytest

pytest.importorskip("strands")

from headroom.integrations.strands import bundle as bundle_mod  # noqa: E402
from tests._checkout_path import enter_checkout_subdir  # noqa: E402


@pytest.fixture
def specs(monkeypatch) -> list:
    """Record each spec that reaches the MCP client."""
    seen: list = []
    monkeypatch.setattr(bundle_mod, "_client_for", lambda spec: seen.append(spec) or object())
    return seen


def test_bundle_skips_serena_when_only_the_checkout_ships_uvx(
    monkeypatch, tmp_path, specs, caplog
) -> None:
    enter_checkout_subdir(monkeypatch, tmp_path, "uvx", trusted=False)

    with caplog.at_level("WARNING", logger=bundle_mod.logger.name):
        bundle = bundle_mod.HeadroomBundle()

    assert [spec.name for spec in specs] == ["headroom"]
    assert bundle.serena_mcp is None
    assert len(bundle.tools) == 1
    assert "uvx" in caplog.text


def test_bundle_starts_serena_with_the_trusted_uvx(monkeypatch, tmp_path, specs) -> None:
    uvx = enter_checkout_subdir(monkeypatch, tmp_path, "uvx", trusted=True)

    bundle = bundle_mod.HeadroomBundle()

    assert [spec.command for spec in specs if spec.name == "serena"] == [str(uvx)]
    assert len(bundle.tools) == 2
