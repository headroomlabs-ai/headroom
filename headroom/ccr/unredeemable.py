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
from typing import Any

from headroom.ccr.tool_calls import client_retrieval_tool_name, extract_tool_name

logger = logging.getLogger(__name__)


def _marker_probe() -> Any:
    from headroom.ccr.tool_injection import CCRToolInjector

    return CCRToolInjector(provider="openai", inject_tool=False, inject_system_instructions=False)


def retrieval_tool_offered(tools: Any) -> bool:
    """Whether ``tools`` declares ``headroom_retrieve`` or a Headroom MCP alias of it.

    Accepts any provider's tool list. Codex's nesting is read too: an
    ``additional_tools`` input item carries the tools, grouped in ``namespace``
    entries (an MCP server's group holds a bare ``headroom_retrieve``).
    """
    return client_retrieval_tool_name([{"name": name} for name in _tool_names(tools)]) is not None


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
    sent: list[Any], originals: Any, *, endpoint: str, request_id: str
) -> list[Any]:
    """``sent`` with each item that gained a CCR marker put back as the client sent it.

    Call it only for a request that offers no retrieval tool. Returns ``sent``
    itself when nothing changed. Items are matched by position, past a leading
    system message the CCR instructions added; when another transform changed
    the count, nothing is restored and a warning is logged.
    """
    if not isinstance(originals, list):
        return sent
    probe = _marker_probe()

    def carries_marker(item: Any) -> bool:
        return bool(probe.marker_hashes(json.dumps(item, ensure_ascii=False)))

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
    restored = [
        original if item != original and carries_marker(item) else item
        for item, original in zip(items, originals, strict=True)
    ]
    changed = sum(1 for a, b in zip(items, restored, strict=True) if a is not b)
    if not changed:
        return sent
    logger.info(
        "[%s] CCR: %s offers no retrieval tool; forwarding %d compressed item(s) "
        "as the client sent them",
        request_id,
        endpoint,
        changed,
    )
    return head + restored
