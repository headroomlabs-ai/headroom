"""Top-level orchestration: register Headroom MCP across detected agents."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable

from headroom.binaries import which_outside_cwd
from headroom.exceptions import ConfigurationError
from headroom.install.runtime import resolve_headroom_command

from .antigravity import AntigravityRegistrar
from .base import MCPRegistrar, RegisterResult, RegisterStatus, ServerSpec
from .claude import ClaudeRegistrar
from .codex import CodexRegistrar
from .grok import GrokRegistrar
from .opencode import OpencodeRegistrar

#: Default proxy URL used when none is given.
DEFAULT_PROXY_URL = "http://127.0.0.1:8787"
CLAUDE_SERENA_CONTEXT = "claude-code"

#: Name Ix's own ``ix mcp install`` registers its MCP server under.
IX_MCP_SERVER_NAME = "ix-memory"


def get_all_registrars() -> list[MCPRegistrar]:
    """Return one instance of every registrar implemented today.

    The list grows as we add adapters for Cursor, Continue, Cline, etc.
    """
    return [
        AntigravityRegistrar(),
        ClaudeRegistrar(),
        CodexRegistrar(),
        GrokRegistrar(),
        OpencodeRegistrar(),
    ]


def build_headroom_spec(proxy_url: str = DEFAULT_PROXY_URL) -> ServerSpec:
    """Construct the canonical :class:`ServerSpec` for the headroom server.

    The spec is identical across agents — every JSON/TOML registrar
    serializes the same shape into its own format.
    """
    env: dict[str, str] = {}
    if proxy_url and proxy_url != DEFAULT_PROXY_URL:
        env["HEADROOM_PROXY_URL"] = proxy_url
    command = resolve_headroom_command()
    return ServerSpec(
        name="headroom",
        command=command[0],
        args=(*command[1:], "mcp", "serve"),
        env=env,
    )


def build_serena_spec(context: str) -> ServerSpec:
    """Construct the canonical Serena MCP server spec for an agent context.

    ``--open-web-dashboard False`` suppresses Serena's browser popup on
    startup. Without this flag every session Headroom wraps with Serena
    opens the Serena dashboard tab, even for users who never created a
    ``~/.serena/serena_config.yml``. The flag
    overrides Serena's own config at startup (it sets
    ``web_dashboard_open_on_launch=False``), so it works regardless of the
    user's local config. The dashboard backend still runs and remains
    reachable at http://localhost:24282/dashboard/ for anyone who wants it —
    only the automatic browser-open is disabled.

    Raises :class:`ConfigurationError` when no trusted ``uvx`` exists. A bare
    ``uvx`` would be looked up again by the MCP client, which does accept the
    relative PATH entries :func:`which_outside_cwd` skips.
    """
    uvx = which_outside_cwd("uvx")
    if uvx is None:
        raise ConfigurationError(
            "uvx was not found in an absolute PATH directory outside the current one; "
            "install uv to use Serena"
        )
    return ServerSpec(
        name="serena",
        command=str(uvx),
        args=(
            # The PyPI package (serena-agent) ships prebuilt wheels; the git
            # source forced a from-source build that fails under proot-based
            # filesystems where uv cannot hardlink into a build venv (#2871).
            "--from",
            "serena-agent",
            "serena",
            "start-mcp-server",
            "--project-from-cwd",
            "--context",
            context,
            "--open-web-dashboard",
            "False",
        ),
    )


def _ix_launcher() -> str:
    """Return the command an agent should spawn to run ``ix``.

    Mirrors Ix's own ``ix mcp install`` so the two produce the same entry: the
    bare name on POSIX (it survives an upgrade that moves the install), and on
    Windows the resolved path of an executable ``where ix`` match. npm ships
    ``ix.cmd`` but no ``ix.exe``, and an agent spawning the bare name through
    CreateProcess never consults PATHEXT, so the bare name cannot start there.
    """
    if os.name != "nt":
        return "ix"
    found = shutil.which("ix")
    extensions = [
        ext.strip().lower()
        for ext in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")
        if ext.strip()
    ]
    if found and any(found.lower().endswith(ext) for ext in extensions):
        return found
    return "ix"


def build_ix_spec() -> ServerSpec:
    """Construct the Ix code-graph MCP server spec.

    Ix (https://github.com/ix-infrastructure/Ix) serves its code graph over
    stdio with ``ix mcp``. The name and command match what ``ix mcp install``
    writes, so a user who already registered Ix themselves gets "already
    registered" rather than a mismatch. Ix keeps its own graph current; the
    repository only has to be mapped once with ``ix map``.
    """
    return ServerSpec(name=IX_MCP_SERVER_NAME, command=_ix_launcher(), args=("mcp",))


def install_everywhere(
    proxy_url: str = DEFAULT_PROXY_URL,
    *,
    agents: Iterable[str] | None = None,
    force: bool = False,
    registrars: Iterable[MCPRegistrar] | None = None,
) -> dict[str, RegisterResult]:
    """Install the headroom MCP server into every detected agent.

    Args:
        proxy_url: URL the MCP server should contact for retrieval.
        agents: If given, only install into agents whose ``name`` matches.
        force: Pass through to each registrar — overwrites mismatched config.
        registrars: Inject a custom registrar list (test seam).

    Returns:
        Dict keyed by registrar name. Includes :attr:`RegisterStatus.NOT_DETECTED`
        entries for agents we know about that aren't installed locally.
    """
    spec = build_headroom_spec(proxy_url)
    selected = list(registrars) if registrars is not None else get_all_registrars()

    if agents is not None:
        agent_set = set(agents)
        selected = [r for r in selected if r.name in agent_set]

    results: dict[str, RegisterResult] = {}
    for registrar in selected:
        if not registrar.detect():
            results[registrar.name] = RegisterResult(
                RegisterStatus.NOT_DETECTED,
                f"{registrar.display_name} not found on this system",
            )
            continue
        results[registrar.name] = registrar.register_server(spec, force=force)

    return results
