"""No lossy cut on a request that cannot retrieve the original.

A CCR marker stands in for content Headroom cut. The model gets that content
back only by calling the retrieval tool, so a marker on a request whose tools
carry no retrieval tool is a cut that can never be undone: the model answers
from the shortened text. This module is the one rule for that case: such items
go upstream as the client sent them.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from headroom.ccr.tool_calls import client_retrieval_tool_name, extract_tool_name

logger = logging.getLogger(__name__)


def marker_probe() -> Any:
    """A scanner whose ``marker_hashes`` finds CCR markers by shape alone."""
    from headroom.ccr.tool_injection import CCRToolInjector

    return CCRToolInjector(provider="openai", inject_tool=False, inject_system_instructions=False)


def retrieval_tool_offered(tools: Any, tool_choice: Any = None) -> bool:
    """Whether ``tools`` declares ``headroom_retrieve`` (or a Headroom MCP alias) the model may call.

    Accepts any provider's tool list. Codex's nesting is read too: an
    ``additional_tools`` input item carries the tools, grouped in ``namespace``
    entries (an MCP server's group holds a bare ``headroom_retrieve``).

    A declared retrieval tool redeems nothing when ``tool_choice`` turns tool
    calls off or forces or allows only other tools. Reads the OpenAI Chat
    (``{"type": "function", "function": {"name"}}``), Responses (``{"type":
    "function", "name"}``, ``allowed_tools``) and Anthropic (``{"type": "none"}``,
    ``{"type": "tool", "name"}``) forms.
    """
    allowed = _allowed_tool_names(tool_choice)
    names = [n for n in _tool_names(tools) if allowed is None or n in allowed]
    return client_retrieval_tool_name([{"name": name} for name in names]) is not None


# Tools that can open a file on the user's machine: shells and file readers.
_FILE_TOOLS = frozenset(
    {
        *("bash", "shell", "local_shell", "run_shell_command", "execute_command", "exec"),
        *("exec_command", "shell_command", "terminal", "run_command", "run_terminal_command"),
        *("read", "read_file", "view"),
    }
)


def file_tools(tools: list[Any]) -> frozenset[str]:
    """The names in ``tools`` of those that open a local file."""
    # OpenAI's hosted shell is named by its type alone, and runs on another machine.
    local = [t for t in tools if not (isinstance(t, dict) and t.get("type") == "shell")]
    return frozenset(name for name in _tool_names(local) if name.lower() in _FILE_TOOLS)


def file_tool_offered(
    tools: list[Any], tool_choice: Any = None, inherited: frozenset[str] = frozenset()
) -> bool:
    """Whether the model may call a tool that opens a local file.

    ``inherited`` are the file tools of the response this request continues.
    """
    allowed = _allowed_tool_names(tool_choice)
    return any(allowed is None or name in allowed for name in file_tools(tools) | inherited)


def _allowed_tool_names(tool_choice: Any) -> set[str] | None:
    """Tool names ``tool_choice`` leaves callable; ``None`` means every declared tool."""
    if isinstance(tool_choice, str):
        return set() if tool_choice == "none" else None
    if not isinstance(tool_choice, dict):
        return None
    kind = tool_choice.get("type")
    if kind in (None, "auto", "any", "required"):
        return None
    if kind == "allowed_tools":
        spec = tool_choice.get("allowed_tools")
        listed = (spec if isinstance(spec, dict) else tool_choice).get("tools")
        if not isinstance(listed, list):
            return set()  # malformed: the provider's to reject
        # A hosted MCP entry names a tool on that server, never a declared function.
        return set(_tool_names([t for t in listed if not _is_hosted_mcp(t)]))
    if kind == "mcp":
        return set()  # only a hosted server's tool, even one sharing a declared function's name
    function = tool_choice.get("function")
    name = tool_choice.get("name") or (function.get("name") if isinstance(function, dict) else None)
    # "none" or a hosted tool forced by type allow nothing else; a named tool only itself.
    return {name} if isinstance(name, str) and name else set()


def _is_hosted_mcp(entry: Any) -> bool:
    return isinstance(entry, dict) and entry.get("type") == "mcp"


def _tool_names(tools: Any) -> list[str]:
    names: list[str] = []
    for tool in tools if isinstance(tools, list) else ():
        if not isinstance(tool, dict):
            continue
        if tool.get("type") in ("additional_tools", "namespace"):
            names += _tool_names(tool.get("tools"))
        elif name := extract_tool_name(tool):
            names.append(name)
    return names


def restore_unredeemable_markers(
    sent: list[Any],
    originals: Any,
    *,
    endpoint: str,
    request_id: str,
    inserted: Callable[[Any], bool] | None = None,
    save: Callable[[Any, Any], Any] | None = None,
) -> list[Any]:
    """``sent`` with each item that gained a CCR marker put back as the client sent it.

    Call it only for a request that offers no retrieval tool. Returns ``sent``
    itself when nothing changed. Items are matched by position, past a leading
    system message the CCR instructions added; when another transform changed
    the count, nothing is restored and a warning is logged. ``inserted`` names
    content blocks the proxy added (proactive expansion): they are kept and
    skipped when blocks are matched to the client's. ``save(original, item)``
    may give the item another way back, such as a file, in place of its markers.
    """
    if not isinstance(originals, list):
        return sent
    probe = marker_probe()

    def hashes(item: Any) -> set[str]:
        return set(probe.marker_hashes(json.dumps(item, ensure_ascii=False)))

    def carries_marker(item: Any) -> bool:
        return bool(hashes(item))

    def gained_marker(item: Any, original: Any) -> bool:
        # A marker the client sent itself is not a cut this request made.
        return bool(hashes(item) - hashes(original))

    # The CCR system instructions can add a leading system message the client
    # never sent. It carries no marker, and the items after it still line up.
    head: list[Any] = []
    items = sent
    if (
        len(sent) == len(originals) + 1
        and isinstance(sent[0], dict)
        and sent[0].get("role") in ("system", "developer")
        and not carries_marker(sent[0])
    ):
        head, items = sent[:1], sent[1:]
    if len(items) != len(originals):
        if any(map(carries_marker, sent)):
            logger.warning(
                "[%s] CCR: %s offers no retrieval tool and its items no longer line up "
                "with the client's; markers go out unredeemable",
                request_id,
                endpoint,
            )
        return sent

    def restore(item: Any, original: Any) -> Any:
        if item == original:
            return item
        if save is not None and gained_marker(item, original):
            saved = save(original, item)
            if not gained_marker(saved, original):
                return saved
        content, original_content = (
            (item.get("content"), original.get("content"))
            if isinstance(item, dict) and isinstance(original, dict)
            else (None, None)
        )
        # Blocks the proxy inserted (``inserted``) have no client original:
        # they stay where they are and the client blocks around them align.
        aligned = (
            [k for k, block in enumerate(content) if inserted is None or not inserted(block)]
            if isinstance(content, list)
            else []
        )
        if (
            isinstance(content, list)
            and isinstance(original_content, list)
            and len(aligned) >= len(original_content)
        ):
            # Block by block, each against its own original: a new cut can
            # share a hash with a client marker elsewhere in the message. A
            # block a later pass appended or extended (injected memory) stays.
            reverted = False
            blocks = list(content)
            for k, old in zip(aligned, original_content):
                if gained_marker(content[k], old):
                    blocks[k] = old
                    reverted = True
            patched = {**item, "content": blocks} if reverted else item
            if not gained_marker(patched, original):
                return patched
            return original
        return original if gained_marker(item, original) else item

    restored = [restore(item, original) for item, original in zip(items, originals, strict=True)]
    changed = sum(1 for a, b in zip(items, restored, strict=True) if a is not b)
    if not changed:
        return sent
    logger.info(
        "[%s] CCR: %s offers no retrieval tool; forwarding %d compressed item(s) %s",
        request_id,
        endpoint,
        changed,
        "as the client sent them" if save is None else "with their originals in files",
    )
    return head + restored
