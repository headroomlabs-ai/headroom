"""Integration tests for MCP CLI commands.

These are real tests that:
- Actually write/read config files
- Test actual CLI behavior
- Test MCP server initialization (when MCP SDK is available)
"""

import os
import shutil
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from click.testing import CliRunner

from headroom.cli.main import main
from headroom.mcp_registry.base import ServerSpec

# Check if MCP SDK is available
try:
    import mcp  # noqa: F401

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


@pytest.fixture
def mock_mcp_available():
    """Mock MCP SDK as available for testing install/uninstall commands."""
    mock_mcp = MagicMock()
    with patch.dict(sys.modules, {"mcp": mock_mcp}):
        yield mock_mcp


class FakeRegistrar:
    name = "fake"
    display_name = "Fake Agent"

    def __init__(self, *, configured: bool = True) -> None:
        self.configured = configured
        self.removed: list[str] = []

    def detect(self) -> bool:
        return True

    def get_server(self, server_name: str) -> ServerSpec | None:
        if self.configured and server_name == "headroom":
            return ServerSpec(name="headroom", command="headroom", args=("mcp", "serve"))
        return None

    def unregister_server(self, server_name: str) -> bool:
        if self.configured and server_name == "headroom":
            self.configured = False
            self.removed.append(server_name)
            return True
        return False


#
# Note: Tests for the 'mcp install' command's writes/idempotency/CLI-vs-file
# fallback used to live here, but they were tightly coupled to private
# module globals (config paths, shutil.which) and exercised the same surface
# already covered by:
#   - tests/test_mcp_registry/test_claude_registrar.py (file/CLI behavior
#     with proper constructor injection — no patches)
#   - tests/test_mcp_registry/test_install.py (orchestrator semantics with
#     fake registrars)
# Removing the duplicates leaves the CLI as glue: argument parsing +
# output formatting, which is straightforward and not worth its own test
# layer.


class TestMCPUninstallCommand:
    """Test 'headroom mcp uninstall' command."""

    def test_uninstall_removes_headroom(self, mock_mcp_available):
        """Uninstall removes headroom through detected registrars."""
        registrar = FakeRegistrar()

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            result = runner.invoke(main, ["mcp", "uninstall"])

        assert result.exit_code == 0
        assert "removed" in result.output.lower()
        assert registrar.removed == ["headroom"]

    def test_uninstall_checks_only_headroom_servers(self):
        """Uninstall only asks registrars to remove Headroom-owned servers."""
        registrar = FakeRegistrar()

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            result = runner.invoke(main, ["mcp", "uninstall"])

        assert result.exit_code == 0
        assert registrar.removed == ["headroom"]

    def test_uninstall_no_config_file(self):
        """Uninstall with no config file exits cleanly."""
        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[]):
            result = runner.invoke(main, ["mcp", "uninstall"])

        assert result.exit_code == 0
        assert "nothing to uninstall" in result.output.lower()

    def test_uninstall_not_configured(self):
        """Uninstall when headroom not in config exits cleanly."""
        registrar = FakeRegistrar(configured=False)

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            result = runner.invoke(main, ["mcp", "uninstall"])

        assert result.exit_code == 0
        assert "not configured" in result.output.lower()

    def test_uninstall_agent_filter_restricts_registrars(self):
        """--agent limits uninstallation to the named registrars."""
        antigravity = FakeRegistrar()
        antigravity.name = "antigravity"
        claude = FakeRegistrar()
        claude.name = "claude"

        runner = CliRunner()
        with patch(
            "headroom.mcp_registry.get_all_registrars",
            return_value=[antigravity, claude],
        ):
            result = runner.invoke(main, ["mcp", "uninstall", "--agent", "antigravity"])

        assert result.exit_code == 0
        assert antigravity.removed == ["headroom"]
        assert claude.removed == []

    def test_uninstall_agent_filter_no_match_exits_nonzero(self):
        """--agent with no matching registrar exits non-zero."""
        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[FakeRegistrar()]):
            result = runner.invoke(main, ["mcp", "uninstall", "--agent", "bogus"])

        assert result.exit_code == 1
        assert "no agents matched" in result.output.lower()


class TestMCPStatusCommand:
    """Test 'headroom mcp status' command."""

    def test_status_not_configured(self):
        """Status shows not configured when no config."""
        runner = CliRunner()
        registrar = FakeRegistrar(configured=False)
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            result = runner.invoke(main, ["mcp", "status"])

        assert result.exit_code == 0
        assert "MCP SDK" in result.output
        # Should show not configured
        assert (
            "✗" in result.output
            or "Not configured" in result.output.lower()
            or "No config" in result.output
        )

    def test_status_configured(self, mock_mcp_available):
        """Status reports configured when a registrar has headroom."""
        registrar = FakeRegistrar(configured=True)

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            result = runner.invoke(main, ["mcp", "status"])

        assert result.exit_code == 0
        assert "✓ Configured" in result.output


class TestMCPServeCommand:
    """Test 'headroom mcp serve' command."""

    def test_serve_help(self):
        """Serve command shows help."""
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "serve", "--help"])

        assert result.exit_code == 0
        assert "transport" in result.output
        assert "host" in result.output
        assert "port" in result.output
        assert "path" in result.output
        assert "token" in result.output
        assert "proxy-url" in result.output
        assert "debug" in result.output

    def test_serve_defaults_to_stdio(self):
        """Serve command defaults to stdio transport."""
        fake_server = MagicMock()
        fake_server.run_stdio = AsyncMock()
        fake_server.run_streamable_http = AsyncMock()
        fake_server.cleanup = AsyncMock()

        runner = CliRunner()
        with patch("headroom.ccr.mcp_server.create_ccr_mcp_server", return_value=fake_server):
            result = runner.invoke(main, ["mcp", "serve"])

        assert result.exit_code == 0
        fake_server.run_stdio.assert_awaited_once()
        fake_server.run_streamable_http.assert_not_awaited()
        fake_server.cleanup.assert_awaited_once()

    def test_serve_http_transport_uses_http_settings(self):
        """Serve command uses HTTP transport when requested with mixed-case input."""
        fake_server = MagicMock()
        fake_server.run_stdio = AsyncMock()
        fake_server.run_streamable_http = AsyncMock()
        fake_server.cleanup = AsyncMock()

        runner = CliRunner()
        with patch("headroom.ccr.mcp_server.create_ccr_mcp_server", return_value=fake_server):
            result = runner.invoke(
                main,
                [
                    "mcp",
                    "serve",
                    "--transport",
                    "HTTP",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "9191",
                    "--path",
                    "/mcp",
                    "--token",
                    "test-token",
                ],
            )

        assert result.exit_code == 0
        fake_server.run_stdio.assert_not_awaited()
        fake_server.run_streamable_http.assert_awaited_once_with(
            host="0.0.0.0",
            port=9191,
            path="/mcp",
            debug=False,
            token="test-token",
        )
        fake_server.cleanup.assert_awaited_once()

    def test_serve_http_refuses_non_loopback_bind_without_token(self, monkeypatch):
        """A non-loopback HTTP bind with no token fails closed before serving."""
        monkeypatch.delenv("HEADROOM_MCP_TOKEN", raising=False)
        monkeypatch.delenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", raising=False)
        fake_server = MagicMock()
        fake_server.run_stdio = AsyncMock()
        fake_server.run_streamable_http = AsyncMock()
        fake_server.cleanup = AsyncMock()

        runner = CliRunner()
        with patch("headroom.ccr.mcp_server.create_ccr_mcp_server", return_value=fake_server):
            result = runner.invoke(
                main, ["mcp", "serve", "--transport", "http", "--host", "0.0.0.0"]
            )

        assert result.exit_code != 0, result.output
        assert "Refusing to bind '0.0.0.0'" in result.output
        assert "HEADROOM_MCP_TOKEN" in result.output
        assert "HEADROOM_ALLOW_UNAUTHENTICATED_BIND" in result.output
        assert "Traceback" not in result.output
        fake_server.run_streamable_http.assert_not_awaited()
        fake_server.cleanup.assert_not_awaited()

    def test_serve_http_empty_host_normalizes_to_loopback(self, monkeypatch):
        """An empty --host must bind the loopback default, not all interfaces."""
        monkeypatch.delenv("HEADROOM_MCP_TOKEN", raising=False)
        monkeypatch.delenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", raising=False)
        fake_server = MagicMock()
        fake_server.run_stdio = AsyncMock()
        fake_server.run_streamable_http = AsyncMock()
        fake_server.cleanup = AsyncMock()

        runner = CliRunner()
        with patch("headroom.ccr.mcp_server.create_ccr_mcp_server", return_value=fake_server):
            result = runner.invoke(main, ["mcp", "serve", "--transport", "http", "--host", ""])

        assert result.exit_code == 0, result.output
        fake_server.run_streamable_http.assert_awaited_once_with(
            host="127.0.0.1",
            port=8788,
            path="/mcp",
            debug=False,
            token=None,
        )

    @pytest.mark.parametrize("bad_token", ["team€2026", "has space"])
    def test_serve_http_refuses_unusable_token(self, monkeypatch, bad_token):
        """A token that cannot appear in an Authorization header fails startup."""
        monkeypatch.delenv("HEADROOM_MCP_TOKEN", raising=False)
        monkeypatch.delenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", raising=False)
        fake_server = MagicMock()
        fake_server.run_stdio = AsyncMock()
        fake_server.run_streamable_http = AsyncMock()
        fake_server.cleanup = AsyncMock()

        runner = CliRunner()
        with patch("headroom.ccr.mcp_server.create_ccr_mcp_server", return_value=fake_server):
            result = runner.invoke(
                main,
                [
                    "mcp",
                    "serve",
                    "--transport",
                    "http",
                    "--host",
                    "0.0.0.0",
                    "--token",
                    bad_token,
                ],
            )

        assert result.exit_code != 0, result.output
        assert "ASCII Bearer token" in result.output
        assert bad_token not in result.output
        assert "Traceback" not in result.output
        fake_server.run_streamable_http.assert_not_awaited()

    def test_serve_http_refuses_unusable_env_token(self, monkeypatch):
        monkeypatch.setenv("HEADROOM_MCP_TOKEN", "team€2026")
        monkeypatch.delenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", raising=False)
        fake_server = MagicMock()
        fake_server.run_streamable_http = AsyncMock()

        runner = CliRunner()
        with patch("headroom.ccr.mcp_server.create_ccr_mcp_server", return_value=fake_server):
            result = runner.invoke(
                main, ["mcp", "serve", "--transport", "http", "--host", "0.0.0.0"]
            )

        assert result.exit_code != 0, result.output
        assert "ASCII Bearer token" in result.output
        assert "team€2026" not in result.output
        fake_server.run_streamable_http.assert_not_awaited()

    def test_serve_http_reads_token_from_env(self, monkeypatch):
        """HEADROOM_MCP_TOKEN satisfies the non-loopback bind policy."""
        monkeypatch.setenv("HEADROOM_MCP_TOKEN", "env-token")
        monkeypatch.delenv("HEADROOM_ALLOW_UNAUTHENTICATED_BIND", raising=False)
        fake_server = MagicMock()
        fake_server.run_stdio = AsyncMock()
        fake_server.run_streamable_http = AsyncMock()
        fake_server.cleanup = AsyncMock()

        runner = CliRunner()
        with patch("headroom.ccr.mcp_server.create_ccr_mcp_server", return_value=fake_server):
            result = runner.invoke(
                main, ["mcp", "serve", "--transport", "http", "--host", "0.0.0.0"]
            )

        assert result.exit_code == 0, result.output
        fake_server.run_streamable_http.assert_awaited_once_with(
            host="0.0.0.0",
            port=8788,
            path="/mcp",
            debug=False,
            token="env-token",
        )


@pytest.mark.skipif(not MCP_AVAILABLE, reason="MCP SDK not installed")
class TestMCPServerInitialization:
    """Test actual MCP server creation.

    These tests require the MCP SDK to be installed.
    """

    def test_mcp_server_can_be_created(self):
        """MCP server can be instantiated."""
        from headroom.ccr.mcp_server import create_ccr_mcp_server

        server = create_ccr_mcp_server()
        assert server is not None
        assert server.proxy_url == "http://127.0.0.1:8787"

    def test_mcp_server_with_custom_url(self):
        """MCP server accepts custom proxy URL."""
        from headroom.ccr.mcp_server import create_ccr_mcp_server

        server = create_ccr_mcp_server(proxy_url="http://custom:9000")
        assert server.proxy_url == "http://custom:9000"

    def test_mcp_server_has_correct_tool_name(self):
        """MCP server is configured for headroom_retrieve tool."""
        from headroom.ccr.mcp_server import create_ccr_mcp_server
        from headroom.ccr.tool_injection import CCR_TOOL_NAME

        server = create_ccr_mcp_server()

        # Verify the server was created with correct configuration
        assert server.server is not None
        assert server.server.name == "headroom"
        # The tool name should be headroom_retrieve
        assert CCR_TOOL_NAME == "headroom_retrieve"


#
# Tests for "install via claude CLI" used to live here, exercising
# subprocess.run patches against the old direct CLI invocation. Equivalent
# coverage now lives in tests/test_mcp_registry/test_claude_registrar.py
# using constructor injection (`claude_cli="/path/to/fake"`) and bounded
# subprocess.run mocks at the registrar boundary — no module-level patches.


class TestMCPUninstallWithRegistrars:
    """Test mcp_uninstall delegates to registrars."""

    def test_uninstall_reports_removed_registrar_server(self):
        registrar = FakeRegistrar(configured=True)

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            result = runner.invoke(main, ["mcp", "uninstall"])

        assert result.exit_code == 0
        assert "Fake Agent" in result.output
        assert registrar.removed == ["headroom"]

    def test_uninstall_skips_unconfigured_registrar(self):
        registrar = FakeRegistrar(configured=False)

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            result = runner.invoke(main, ["mcp", "uninstall"])

        assert result.exit_code == 0
        assert "nothing to uninstall" in result.output.lower()
        assert registrar.removed == []

    def test_uninstall_reports_incomplete_cleanup_and_exits_nonzero(self, tmp_path, monkeypatch):
        # Issue #5129: an Antigravity cache that could not be deleted was
        # reported as "removed" with exit code 0.
        from headroom.mcp_registry import AntigravityRegistrar

        registrar = AntigravityRegistrar(home_dir=tmp_path)
        registrar.register_server(ServerSpec(name="headroom", command="headroom"))
        cache_dir = tmp_path / ".gemini" / "antigravity" / "mcp" / "headroom"
        cache_dir.mkdir(parents=True)

        def deny(path):
            if not path.exists():
                raise FileNotFoundError(path)
            raise PermissionError(13, "Permission denied", str(path))

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            with monkeypatch.context() as patched:
                patched.setattr(shutil, "rmtree", deny)
                failed = runner.invoke(main, ["mcp", "uninstall", "--agent", "antigravity"])
            retried = runner.invoke(main, ["mcp", "uninstall", "--agent", "antigravity"])

        assert failed.exit_code == 1
        assert "Antigravity IDE: could not delete the MCP cache" in failed.output
        assert str(cache_dir) in failed.output
        assert "removed" not in failed.output.replace("a removed server", "")
        assert "nothing to uninstall" not in failed.output.lower()

        assert retried.exit_code == 0
        assert "Antigravity IDE: removed headroom" in retried.output
        assert not cache_dir.exists()

    @pytest.mark.skipif(
        os.name == "nt" or getattr(os, "geteuid", lambda: 0)() == 0,
        reason="needs POSIX permissions that the current user cannot bypass",
    )
    def test_uninstall_reports_a_cache_it_is_not_allowed_to_look_at(self, tmp_path):
        # A cache whose parent denies traversal is not "no cache": the lookup
        # fails with PermissionError and the directory is still there.
        from headroom.mcp_registry import AntigravityRegistrar

        registrar = AntigravityRegistrar(home_dir=tmp_path)
        registrar.register_server(ServerSpec(name="headroom", command="headroom"))
        cache_dir = tmp_path / ".gemini" / "antigravity" / "mcp" / "headroom"
        cache_dir.mkdir(parents=True)

        runner = CliRunner()
        with patch("headroom.mcp_registry.get_all_registrars", return_value=[registrar]):
            cache_dir.parent.chmod(0o000)
            try:
                denied = runner.invoke(main, ["mcp", "uninstall", "--agent", "antigravity"])
            finally:
                cache_dir.parent.chmod(0o755)
            retried = runner.invoke(main, ["mcp", "uninstall", "--agent", "antigravity"])

        assert denied.exit_code == 1
        assert "Antigravity IDE: could not delete the MCP cache for 'headroom'" in denied.output
        assert str(cache_dir) in denied.output
        assert "Permission denied" in denied.output

        assert retried.exit_code == 0
        assert not cache_dir.exists()
