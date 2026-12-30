"""Tool-search deferral must not mutate the client's ``tools`` (#4172).

``inject_tool_search_deferral`` returns a new list. When the client's tools
cache breakpoint sits on a tool that gets deferred, the marker moves to the last
resident real tool. That relocation used to write ``cache_control`` straight
onto the client's own resident tool dict, so the original request gained a
second breakpoint and any later read of it (affinity, cache-marker decisions)
saw a request the client never sent.
"""

from copy import deepcopy
from typing import Any

from headroom.proxy.helpers import inject_tool_search_deferral

TTL_1H = {"type": "ephemeral", "ttl": "1h"}


def _tools(marker: Any) -> list[dict[str, Any]]:
    # One core tool stays resident; 11 MCP tools get deferred, and the last one
    # owns the tools-array cache breakpoint (the reproduction from #4172).
    tools: list[dict[str, Any]] = [{"name": "Bash", "input_schema": {"type": "object"}}]
    tools += [
        {"name": f"mcp__example__tool_{i}", "input_schema": {"type": "object"}} for i in range(11)
    ]
    tools[-1]["cache_control"] = marker
    return tools


def test_relocating_the_breakpoint_leaves_the_input_unchanged() -> None:
    tools = _tools(TTL_1H)
    before = deepcopy(tools)

    out = inject_tool_search_deferral(tools, core_tools=frozenset({"Bash"}))

    assert out is not tools, "deferral did not apply; fixture no longer triggers it"
    assert tools == before, "input tools were mutated"
    assert "cache_control" not in tools[0]


def test_only_the_returned_resident_tool_carries_the_exact_marker() -> None:
    tools = _tools(TTL_1H)

    out = inject_tool_search_deferral(tools, core_tools=frozenset({"Bash"}))

    resident = [t for t in out if t.get("name") == "Bash"]
    assert len(resident) == 1
    assert resident[0]["cache_control"] == TTL_1H
    assert resident[0] is not tools[0]
    # The relocated marker is its own dict, not shared with the input.
    assert resident[0]["cache_control"] is not tools[-1]["cache_control"]
    markers = [t for t in out if "cache_control" in t]
    assert markers == resident, "deferred entries must not keep a breakpoint"


def test_bare_marker_relocation_leaves_the_input_unchanged() -> None:
    # A non-dict marker falls back to a plain ephemeral breakpoint; the input
    # must still come back untouched.
    tools = _tools(True)
    before = deepcopy(tools)

    out = inject_tool_search_deferral(tools, core_tools=frozenset({"Bash"}))

    assert tools == before
    assert [t["cache_control"] for t in out if "cache_control" in t] == [{"type": "ephemeral"}]


def test_untouched_entries_keep_identity() -> None:
    # Resident tools that need no marker are passed through as-is.
    tools = _tools(TTL_1H)
    tools.insert(1, {"name": "Read", "input_schema": {"type": "object"}})

    out = inject_tool_search_deferral(tools, core_tools=frozenset({"Bash", "Read"}))

    assert any(t is tools[0] for t in out), "non-anchored resident tool was copied"
    assert not any(t is tools[1] for t in out), "anchored resident tool was not copied"
    assert "cache_control" not in tools[1]
