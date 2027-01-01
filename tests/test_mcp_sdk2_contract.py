"""Contract tests against the REAL MCP SDK (no stub).

Every other MCP test in this suite goes through ``tests/_mcp_stub.py``, which
replaces the SDK in ``sys.modules``. That is fast and dependency-free, but it
means a breaking change in the real SDK is invisible: the ``mcp`` 2.0.0 release
removed the ``Server.list_tools()``/``call_tool()`` decorators and every stubbed
test stayed green while ``headroom mcp serve`` crashed on startup for anyone who
installed it (#2642).

These tests import the SDK for real so that class of breakage fails here first.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

# ``mcp`` is an optional extra; skip rather than fail where it isn't installed.
mcp_types = pytest.importorskip("mcp.types", reason="mcp SDK not installed")
mcp_server = pytest.importorskip("mcp.server", reason="mcp SDK not installed")

from headroom.ccr.mcp_server import (  # noqa: E402 - must follow importorskip
    CCR_TOOL_NAME,
    COMPRESS_TOOL_NAME,
    READ_TOOL_NAME,
    STATS_TOOL_NAME,
    HeadroomMCPServer,
    _request_ctx,
)


def _server() -> HeadroomMCPServer:
    return HeadroomMCPServer(proxy_url="http://127.0.0.1:8787")


def _client_ctx(name: str) -> SimpleNamespace:
    """Stand-in for ``ServerRequestContext`` carrying the SDK's real client params.

    ``client_params`` is the SDK's own ``InitializeRequestParams``, not a stand-in:
    a hand-made object with SDK 1's ``clientInfo`` name kept this test green while
    every SDK 2 client was recorded as "unknown".
    """
    params = mcp_types.InitializeRequestParams(
        protocol_version="2025-06-18",
        capabilities=mcp_types.ClientCapabilities(),
        client_info=mcp_types.Implementation(name=name, version="1.0"),
    )
    return SimpleNamespace(session=SimpleNamespace(client_params=params))


def test_sdk_registers_handlers_via_constructor_not_decorators() -> None:
    """The canary: 2.x dropped the decorator surface headroom used to rely on.

    If a future SDK reintroduces or re-removes either shape, this fails loudly
    instead of surfacing as a startup crash in front of a user.
    """
    assert not hasattr(mcp_server.Server, "list_tools")
    assert not hasattr(mcp_server.Server, "call_tool")
    # ``request_context`` moved to a per-call handler argument.
    assert not hasattr(mcp_server.Server, "request_context")


def test_server_constructs_and_advertises_tools_capability() -> None:
    srv = _server()
    opts = srv.server.create_initialization_options()
    assert opts.capabilities.tools is not None


def test_list_tools_returns_typed_result() -> None:
    result = asyncio.run(_server()._on_list_tools(None, None))
    assert isinstance(result, mcp_types.ListToolsResult)
    names = {t.name for t in result.tools}
    assert {COMPRESS_TOOL_NAME, CCR_TOOL_NAME, STATS_TOOL_NAME} <= names


def test_stats_tool_hidden_and_refused_when_disabled(monkeypatch) -> None:
    monkeypatch.setattr("headroom.ccr.mcp_server._STATS_ENABLED", False)
    srv = _server()
    names = {t.name for t in asyncio.run(srv._on_list_tools(None, None)).tools}
    assert STATS_TOOL_NAME not in names
    assert {COMPRESS_TOOL_NAME, CCR_TOOL_NAME} <= names
    params = mcp_types.CallToolRequestParams(name=STATS_TOOL_NAME, arguments={})
    result = asyncio.run(srv._on_call_tool(None, params))
    assert f"Unknown tool: {STATS_TOOL_NAME}" in result.content[0].text


def test_call_tool_returns_typed_result_and_dispatches_on_params_name() -> None:
    params = mcp_types.CallToolRequestParams(name="nope", arguments={})
    result = asyncio.run(_server()._on_call_tool(None, params))
    assert isinstance(result, mcp_types.CallToolResult)
    assert "Unknown tool: nope" in result.content[0].text


def test_call_tool_tolerates_omitted_arguments() -> None:
    """2.x types ``arguments`` as optional; the ``_handle_*`` helpers call ``.get()``."""
    params = mcp_types.CallToolRequestParams(name="nope")
    result = asyncio.run(_server()._on_call_tool(None, params))
    assert isinstance(result, mcp_types.CallToolResult)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        pytest.param("nope", {}, id="unknown tool"),
        pytest.param(COMPRESS_TOOL_NAME, {}, id="compress without content"),
        pytest.param(COMPRESS_TOOL_NAME, {"content": 5}, id="exception in the handler"),
        pytest.param(CCR_TOOL_NAME, {}, id="retrieve without hash"),
        pytest.param(CCR_TOOL_NAME, {"hash": "0" * 24}, id="retrieve an unknown hash"),
        pytest.param(READ_TOOL_NAME, {}, id="read without file_path"),
        pytest.param(READ_TOOL_NAME, {"file_path": "none.txt"}, id="read a missing file"),
        pytest.param(READ_TOOL_NAME, {"file_path": "."}, id="read a directory"),
        pytest.param(READ_TOOL_NAME, {"file_path": "../x"}, id="read outside the workspace"),
    ],
)
def test_failed_call_is_marked_is_error(name, arguments, monkeypatch, tmp_path) -> None:
    """Without the flag a client shows a failed call as a successful one."""
    monkeypatch.setattr("headroom.ccr.mcp_server._READ_ENABLED", True)
    monkeypatch.setenv("HEADROOM_MCP_READ_ROOTS", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    params = mcp_types.CallToolRequestParams(name=name, arguments=arguments)
    result = asyncio.run(_server()._on_call_tool(None, params))
    assert json.loads(result.content[0].text)["error"]
    assert result.is_error is True


def test_successful_call_is_not_marked_is_error(monkeypatch, tmp_path) -> None:
    """A file or an original that talks about errors is still a good answer."""
    monkeypatch.setattr("headroom.ccr.mcp_server._READ_ENABLED", True)
    monkeypatch.setenv("HEADROOM_MCP_READ_ROOTS", str(tmp_path))
    text = '{"error": "card declined"}'
    (tmp_path / "answer.json").write_text(text)
    srv = _server()

    def call(name, **arguments):
        params = mcp_types.CallToolRequestParams(name=name, arguments=arguments)
        return asyncio.run(srv._on_call_tool(None, params))

    compressed = call(COMPRESS_TOOL_NAME, content=text)
    retrieved = call(CCR_TOOL_NAME, hash=json.loads(compressed.content[0].text)["hash"])
    read = call(READ_TOOL_NAME, file_path=str(tmp_path / "answer.json"))
    assert json.loads(retrieved.content[0].text)["original_content"] == text
    for result in (compressed, retrieved, read, call(STATS_TOOL_NAME)):
        assert not result.is_error, result.content[0].text


def test_current_client_resolves_from_request_context() -> None:
    """Replaces the removed ``Server.request_context`` lookup.

    ``_current_client`` swallows all exceptions and returns "unknown", so a broken
    port degrades silently into mis-attributed savings rather than crashing. Assert
    the name actually resolves, not merely that the call survives.
    """
    srv = _server()
    token = _request_ctx.set(_client_ctx("claude-code"))
    try:
        assert srv._current_client() == "claude-code"
    finally:
        _request_ctx.reset(token)
    assert srv._current_client() == "unknown"


def test_request_context_does_not_leak_between_calls() -> None:
    """A ContextVar left set would mis-attribute the next call's client."""
    srv = _server()
    params = mcp_types.CallToolRequestParams(name="nope", arguments={})
    asyncio.run(srv._on_call_tool(_client_ctx("claude-code"), params))
    assert _request_ctx.get(None) is None
