"""Generic MCP server registration across coding agents.

The MCP protocol is universal but each agent's *registration* mechanism is
not — Claude Code uses its own CLI + ``~/.claude/.claude.json``, Cursor
writes ``~/.cursor/mcp.json``, Codex patches a TOML file, and so on. This
module provides a uniform interface so headroom can install its MCP server
(``headroom mcp serve``) into every detected agent.

Wave 1 ships :class:`ClaudeRegistrar`. Other registrars (Cursor, Codex,
Continue, Cline, Windsurf, Goose, OpenHands) are added in subsequent waves
without changing the calling code.
"""

from __future__ import annotations

from .antigravity import AntigravityRegistrar
from .base import MCPRegistrar, MCPUnregisterError, RegisterResult, RegisterStatus, ServerSpec
from .claude import ClaudeConfigMutationError, ClaudeRegistrar
from .codex import CodexRegistrar
from .display import any_succeeded, format_result, format_results
from .grok import GrokRegistrar
from .install import (
    CLAUDE_SERENA_CONTEXT,
    DEFAULT_PROXY_URL,
    IX_MCP_SERVER_NAME,
    build_headroom_spec,
    build_ix_spec,
    build_serena_spec,
    get_all_registrars,
    install_everywhere,
)
from .opencode import OpencodeRegistrar
from .server_json import build_server_json, render_server_json

__all__ = [
    "DEFAULT_PROXY_URL",
    "CLAUDE_SERENA_CONTEXT",
    "IX_MCP_SERVER_NAME",
    "AntigravityRegistrar",
    "ClaudeConfigMutationError",
    "ClaudeRegistrar",
    "CodexRegistrar",
    "GrokRegistrar",
    "MCPRegistrar",
    "MCPUnregisterError",
    "OpencodeRegistrar",
    "RegisterResult",
    "RegisterStatus",
    "ServerSpec",
    "any_succeeded",
    "build_headroom_spec",
    "build_ix_spec",
    "build_serena_spec",
    "build_server_json",
    "format_result",
    "format_results",
    "get_all_registrars",
    "install_everywhere",
    "render_server_json",
]
