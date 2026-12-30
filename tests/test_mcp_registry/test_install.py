"""Tests for the install_everywhere orchestrator."""

from __future__ import annotations

from pathlib import Path

import pytest

from headroom.exceptions import ConfigurationError
from headroom.mcp_registry.base import (
    MCPRegistrar,
    RegisterResult,
    RegisterStatus,
    ServerSpec,
)
from headroom.mcp_registry.install import (
    DEFAULT_PROXY_URL,
    build_headroom_spec,
    build_serena_spec,
    install_everywhere,
)
from tests._checkout_path import enter_checkout_subdir


class _FakeRegistrar(MCPRegistrar):
    """Minimal registrar for orchestrator tests."""

    def __init__(
        self,
        name: str,
        *,
        detected: bool = True,
        register_result: RegisterResult | None = None,
    ) -> None:
        self.name = name
        self.display_name = name.title()
        self._detected = detected
        self._register_result = register_result or RegisterResult(RegisterStatus.REGISTERED, "ok")
        self.calls: list[ServerSpec] = []

    def detect(self) -> bool:
        return self._detected

    def get_server(self, server_name: str) -> ServerSpec | None:
        return None

    def register_server(self, spec: ServerSpec, *, force: bool = False) -> RegisterResult:
        self.calls.append(spec)
        return self._register_result

    def unregister_server(self, server_name: str) -> bool:
        return True


# ----------------------------------------------------------------------
# build_headroom_spec
# ----------------------------------------------------------------------


def test_build_spec_default_proxy_no_env(monkeypatch) -> None:
    monkeypatch.setattr(
        "headroom.mcp_registry.install.resolve_headroom_command",
        lambda: ["/opt/headroom/bin/headroom"],
    )
    spec = build_headroom_spec()
    assert spec.name == "headroom"
    assert spec.command == "/opt/headroom/bin/headroom"
    assert spec.args == ("mcp", "serve")
    assert spec.env == {}


def test_build_spec_custom_proxy_sets_env() -> None:
    spec = build_headroom_spec("http://127.0.0.1:9999")
    assert spec.env == {"HEADROOM_PROXY_URL": "http://127.0.0.1:9999"}


def test_build_spec_default_url_omits_env() -> None:
    spec = build_headroom_spec(DEFAULT_PROXY_URL)
    assert spec.env == {}


def test_build_spec_falls_back_to_python_module_when_no_binary(monkeypatch) -> None:
    monkeypatch.setattr("headroom.install.runtime.which_outside_cwd", lambda name: None)
    monkeypatch.setattr("headroom.install.runtime.sys.executable", "/usr/bin/python")

    spec = build_headroom_spec()

    assert spec.command == "/usr/bin/python"
    assert spec.args == ("-P", "-m", "headroom.cli", "mcp", "serve")
    assert spec.env == {}


@pytest.fixture
def _installed_uvx(monkeypatch) -> None:
    monkeypatch.setattr(
        "headroom.mcp_registry.install.which_outside_cwd",
        lambda name: Path("/usr/local/bin/uvx"),
    )


@pytest.mark.usefixtures("_installed_uvx")
def test_build_serena_spec_uses_agent_context() -> None:
    spec = build_serena_spec("codex")
    assert spec.name == "serena"
    assert spec.command == "/usr/local/bin/uvx"
    assert spec.args == (
        # PyPI package with prebuilt wheels, not the git source (#2871).
        "--from",
        "serena-agent",
        "serena",
        "start-mcp-server",
        "--project-from-cwd",
        "--context",
        "codex",
        "--open-web-dashboard",
        "False",
    )
    assert spec.env == {}


def test_build_serena_spec_uses_a_trusted_uvx(monkeypatch, tmp_path) -> None:
    uvx = enter_checkout_subdir(monkeypatch, tmp_path, "uvx", trusted=True)
    assert build_serena_spec("codex").command == str(uvx)


def test_build_serena_spec_refuses_a_uvx_shipped_by_the_checkout(monkeypatch, tmp_path) -> None:
    """A bare ``uvx`` would let the MCP client search the relative entry again."""
    enter_checkout_subdir(monkeypatch, tmp_path, "uvx", trusted=False)
    with pytest.raises(ConfigurationError, match="uvx"):
        build_serena_spec("codex")


@pytest.mark.usefixtures("_installed_uvx")
def test_build_serena_spec_uses_pypi_not_git_source() -> None:
    """Serena is installed from the PyPI package (prebuilt wheels), not the git
    source, which forces a from-source build that fails under proot-based
    filesystems where uv cannot hardlink into a build venv (#2871)."""
    spec = build_serena_spec("codex")
    assert "serena-agent" in spec.args
    assert not any("git+" in arg for arg in spec.args)


@pytest.mark.usefixtures("_installed_uvx")
def test_build_serena_spec_disables_dashboard_popup_by_default() -> None:
    # Headroom installs Serena by default; the dashboard browser tab must not
    # auto-open. The flag overrides the user's serena_config.yml at startup,
    # so this holds even when the user never created a Serena config.
    for context in ("codex", "claude-code"):
        spec = build_serena_spec(context)
        idx = spec.args.index("--open-web-dashboard")
        assert spec.args[idx + 1] == "False"


# ----------------------------------------------------------------------
# install_everywhere
# ----------------------------------------------------------------------


def test_install_everywhere_calls_each_detected_registrar() -> None:
    a = _FakeRegistrar("a")
    b = _FakeRegistrar("b")
    results = install_everywhere(registrars=[a, b])
    assert set(results) == {"a", "b"}
    assert results["a"].status == RegisterStatus.REGISTERED
    assert results["b"].status == RegisterStatus.REGISTERED
    assert len(a.calls) == 1
    assert len(b.calls) == 1


def test_install_everywhere_skips_undetected() -> None:
    detected = _FakeRegistrar("a", detected=True)
    missing = _FakeRegistrar("b", detected=False)
    results = install_everywhere(registrars=[detected, missing])
    assert results["a"].status == RegisterStatus.REGISTERED
    assert results["b"].status == RegisterStatus.NOT_DETECTED
    assert len(detected.calls) == 1
    assert len(missing.calls) == 0


def test_install_everywhere_filters_by_agents() -> None:
    a = _FakeRegistrar("a")
    b = _FakeRegistrar("b")
    c = _FakeRegistrar("c")
    results = install_everywhere(registrars=[a, b, c], agents=["a", "c"])
    assert set(results) == {"a", "c"}
    assert "b" not in results


def test_install_everywhere_passes_proxy_url_into_spec() -> None:
    captured: list[ServerSpec] = []

    class CapturingRegistrar(_FakeRegistrar):
        def register_server(self, spec: ServerSpec, *, force: bool = False) -> RegisterResult:
            captured.append(spec)
            return RegisterResult(RegisterStatus.REGISTERED, "ok")

    reg = CapturingRegistrar("x")
    install_everywhere(proxy_url="http://localhost:9000", registrars=[reg])
    assert len(captured) == 1
    assert captured[0].env == {"HEADROOM_PROXY_URL": "http://localhost:9000"}


def test_install_everywhere_passes_force_flag() -> None:
    captured: list[bool] = []

    class CapturingRegistrar(_FakeRegistrar):
        def register_server(self, spec: ServerSpec, *, force: bool = False) -> RegisterResult:
            captured.append(force)
            return RegisterResult(RegisterStatus.REGISTERED, "ok")

    reg = CapturingRegistrar("x")
    install_everywhere(registrars=[reg], force=True)
    assert captured == [True]


def test_install_everywhere_returns_mismatch_results() -> None:
    mismatched = _FakeRegistrar(
        "a",
        register_result=RegisterResult(RegisterStatus.MISMATCH, "env differs"),
    )
    results = install_everywhere(registrars=[mismatched])
    assert results["a"].status == RegisterStatus.MISMATCH
    assert results["a"].ok is False  # mismatch is NOT a success
