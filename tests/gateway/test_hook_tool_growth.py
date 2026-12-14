"""/v1/compress nets tool definitions a turn hook adds against its saving.

A hook that folds messages but adds a tool (skill search's search tool) sends
those tool tokens too; ``tokens_after`` must include them, as on the chat path.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from headroom.proxy.savings_attribution import from_tags
from headroom.proxy.turn_hooks import register_turn_hook
from tests.gateway.conftest import compress

_LONG = "line of tool output that a hook can fold away entirely " * 60
_ADDED_TOOL = {
    "name": "search_skills",
    "description": "Find a skill by what it does. " * 40,
    "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
}


class _FoldAndAddTool:
    name = savings_source = "skill_search"
    stream_safe = True

    def __init__(self, add_tool: bool) -> None:
        self.add_tool = add_tool

    def on_request(self, ctx: Any) -> None:
        ctx.messages = [{**m, "content": "folded"} for m in ctx.messages]
        if self.add_tool:
            ctx.tools = [*(ctx.tools or []), dict(_ADDED_TOOL)]


def _run(make_headroom_client: Any, *, add_tool: bool) -> dict[str, Any]:
    register_turn_hook(_FoldAndAddTool(add_tool))
    client = make_headroom_client(optimize=False)
    body = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": _LONG}],
        "tools": [{"name": "noop", "description": "x", "input_schema": {"type": "object"}}],
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    resp = compress(client, body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_tools_a_hook_adds_count_as_sent(make_headroom_client) -> None:
    from headroom.proxy.turn_hooks import clear_turn_hooks

    plain = _run(make_headroom_client, add_tool=False)
    clear_turn_hooks()
    grown = _run(make_headroom_client, add_tool=True)
    assert plain["tokens_saved"] > 0
    added = grown["tokens_after"] - plain["tokens_after"]
    assert added > 100  # the search tool's definition
    assert grown["tokens_saved"] == plain["tokens_saved"] - added
    assert grown["tokens_before"] == plain["tokens_before"]


class _AddTextRemoveTools:
    name = savings_source = "rewriter"
    stream_safe = True

    def __init__(self, repeat: int) -> None:
        self.repeat = repeat

    def on_request(self, ctx: Any) -> None:
        ctx.messages = [*ctx.messages, {"role": "user", "content": "steer. " * self.repeat}]
        ctx.tools = []


@pytest.mark.parametrize("session", [False, True], ids=["stateless", "session"])
@pytest.mark.parametrize("repeat", [5, 2_000], ids=["net-positive", "net-negative"])
def test_message_growth_offsets_tools_a_hook_removed(
    make_headroom_client, outcome_spy, repeat, session
) -> None:
    """The opposite signed case on /v1/compress: a hook appends message text
    and drops the tools. The headline is removed tools minus added text,
    clamped once, not the full tool removal."""
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved
    from headroom.tokenizers import get_tokenizer

    register_turn_hook(_AddTextRemoveTools(repeat))
    client = make_headroom_client(optimize=False)
    outcomes = outcome_spy(client)
    before = [{"role": "user", "content": "hi"}]
    body = {
        "model": "claude-sonnet-4-5",
        "messages": before,
        "tools": [dict(_ADDED_TOOL)],
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    if session:
        # Session turns recount the final (post-hook) messages: the added
        # text must not be counted a second time on top of that.
        body["config"] = {"session_id": f"growth-{repeat}"}
    resp = compress(client, body)
    assert resp.status_code == 200, resp.text
    tok = get_tokenizer("claude-sonnet-4-5")
    growth = tok.count_messages(
        [*before, {"role": "user", "content": "steer. " * repeat}]
    ) - tok.count_messages(before)
    removed = tok.count_text(json.dumps([_ADDED_TOOL], default=str))
    net = removed - growth
    assert (net > 0) == (repeat == 5)
    outcome = outcomes[-1]
    headline = headline_tokens_saved(outcome.tokens_saved, outcome.tags)
    # The answer reports the same headline, none of it estimated.
    data = resp.json()
    assert data["tokens_saved"] + data["tool_tokens_saved"] == headline
    assert data["tool_tokens_deferred"] == 0
    # The gateway compacts tool schemas before hooks run: the hook's own ledger
    # covers the compacted schema, and the compaction delta is inside
    # tokens_saved, so the headline is the two together.
    from headroom.proxy.gateway_turn import compact_gateway_tools

    compacted, _ = compact_gateway_tools([dict(_ADDED_TOOL)])
    compaction = removed - tok.count_text(json.dumps(compacted, default=str))
    entries = from_tags(outcome.tags)
    if net > 0:
        (entry,) = entries
        hook_net = entry["details"]["tool_tokens_saved"] + entry["details"]["message_tokens_saved"]
        assert entry["details"]["message_tokens_saved"] < 0
        assert headline == hook_net + compaction == entry["tokens"] + compaction
    else:
        assert entries == []
        assert headline == 0


_STYLE = "Follow the house style guide in every answer. " * 40


class _ShortenSystem:
    name = savings_source = "system_trim"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.system = [
            {**block, "text": "Use the house style."} if block.get("text") == _STYLE else block
            for block in ctx.system
        ]


def test_a_hook_rewriting_the_system_prompt_is_forwarded_and_booked(
    make_headroom_client,
) -> None:
    from headroom.tokenizers import get_tokenizer

    register_turn_hook(_ShortenSystem())
    client = make_headroom_client(optimize=False)
    system = [{"type": "text", "text": _STYLE, "cache_control": {"type": "ephemeral"}}]
    body = {
        "model": "claude-sonnet-4-5",
        "system": system,
        "messages": [{"role": "user", "content": "hi"}],
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    resp = compress(client, body)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    forwarded = out["body"]["system"]
    assert forwarded == [
        {"type": "text", "text": "Use the house style.", "cache_control": {"type": "ephemeral"}}
    ]
    count = get_tokenizer("claude-sonnet-4-5").count_messages
    expected = count([{"role": "system", "content": system}]) - count(
        [{"role": "system", "content": forwarded}]
    )
    assert out["tokens_saved"] + out["tool_tokens_saved"] == expected > 0
    assert "turn_hook:system" in out["transforms_applied"]


def test_steering_appended_to_a_hooked_system_prompt_is_netted_from_its_credit(
    make_headroom_client, outcome_spy, monkeypatch
) -> None:
    """Output shaping on, zero holdout: the gateway appends its steering block
    to the system prompt AFTER the hook's cut was measured. The headline and the
    hook's ledger row are the original prompt minus the forwarded one, steering
    included, not the unshaped cut."""
    from headroom.proxy.savings_attribution import from_tags
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved
    from headroom.tokenizers import get_tokenizer

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    monkeypatch.delenv("HEADROOM_VERBOSITY_LEVEL", raising=False)
    register_turn_hook(_ShortenSystem())
    client = make_headroom_client(optimize=False)
    outcomes = outcome_spy(client)
    system = [{"type": "text", "text": _STYLE, "cache_control": {"type": "ephemeral"}}]
    body = {
        "model": "claude-sonnet-4-5",
        "system": system,
        "messages": [{"role": "user", "content": "hi"}],
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    resp = compress(client, body)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    forwarded = out["body"]["system"]
    assert forwarded[0]["text"] == "Use the house style."
    assert len(forwarded) > 1, "the steering block was not appended"
    assert any(str(t).startswith("output_shaper:verbosity:") for t in out["transforms_applied"])
    count = get_tokenizer("claude-sonnet-4-5").count_messages
    original = count([{"role": "system", "content": system}])
    sent = count([{"role": "system", "content": forwarded}])
    unshaped = count([{"role": "system", "content": forwarded[:1]}])
    steering = sent - unshaped
    assert steering > 0
    expected = original - sent
    assert 0 < expected < original - unshaped
    outcome = outcomes[-1]
    assert headline_tokens_saved(outcome.tokens_saved, outcome.tags) == expected
    assert out["tokens_saved"] + out["tool_tokens_saved"] == expected
    (entry,) = from_tags(outcome.tags)
    assert entry["tokens"] == expected


class _TrimSystemDropTools:
    name = savings_source = "trim_all"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.system = [
            {**block, "text": _STYLE[: -3 * len("Follow the house style guide in every answer. ")]}
            for block in ctx.system
        ]
        ctx.tools = []


def test_steering_beyond_the_system_cut_comes_off_the_tool_saving(
    make_headroom_client, outcome_spy, monkeypatch
) -> None:
    """A hook trims the system prompt by less than the steering block adds and
    removes the tools: the excess steering is netted from the tool saving too,
    so the headline is the original request minus the forwarded one."""
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved
    from headroom.tokenizers import get_tokenizer

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    monkeypatch.delenv("HEADROOM_VERBOSITY_LEVEL", raising=False)
    register_turn_hook(_TrimSystemDropTools())
    client = make_headroom_client(optimize=False)
    outcomes = outcome_spy(client)
    system = [{"type": "text", "text": _STYLE}]
    body = {
        "model": "claude-sonnet-4-5",
        "system": system,
        "tools": [dict(_ADDED_TOOL)],
        "messages": [{"role": "user", "content": "hi"}],
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    resp = compress(client, body)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    forwarded = out["body"]["system"]
    assert len(forwarded) > 1, "the steering block was not appended"
    tok = get_tokenizer("claude-sonnet-4-5")
    count = tok.count_messages
    original = count([{"role": "system", "content": system}])
    sent = count([{"role": "system", "content": forwarded}])
    trimmed = count([{"role": "system", "content": forwarded[:1]}])
    assert sent > original, "steering must exceed the hook's system cut"
    tools = tok.count_text(json.dumps([_ADDED_TOOL], default=str))
    expected = tools + original - sent
    assert 0 < expected < tools
    outcome = outcomes[-1]
    assert headline_tokens_saved(outcome.tokens_saved, outcome.tags) == expected
    assert out["tokens_saved"] + out["tool_tokens_saved"] == expected
    assert trimmed < original


class _TrimSystemGrowMessagesDropTools:
    name = savings_source = "trim_grow"
    stream_safe = True

    def __init__(self, repeat: int) -> None:
        self.repeat = repeat

    def on_request(self, ctx: Any) -> None:
        ctx.system = [{**block, "text": "Use the house style."} for block in ctx.system]
        ctx.messages = [*ctx.messages, {"role": "user", "content": "steer. " * self.repeat}]
        ctx.tools = []


def test_steering_after_message_growth_settles_the_signed_delta_once(
    make_headroom_client, outcome_spy, monkeypatch
) -> None:
    """A hook removes tools, cuts the system prompt and adds message text that
    spends most of the tool saving; steering then exceeds what is left. The
    headline is the whole signed delta, so the spent tool credit is not
    reused to shield the system cut from the steering."""
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved
    from headroom.tokenizers import get_tokenizer

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    monkeypatch.delenv("HEADROOM_VERBOSITY_LEVEL", raising=False)
    tok = get_tokenizer("claude-sonnet-4-5")
    before = [{"role": "user", "content": "hi"}]
    removed = tok.count_text(json.dumps([_ADDED_TOOL], default=str))
    repeat = 1
    while True:
        added = [*before, {"role": "user", "content": "steer. " * (repeat + 1)}]
        if tok.count_messages(added) - tok.count_messages(before) >= removed - 10:
            break
        repeat += 1
    growth = tok.count_messages(
        [*before, {"role": "user", "content": "steer. " * repeat}]
    ) - tok.count_messages(before)
    register_turn_hook(_TrimSystemGrowMessagesDropTools(repeat))
    client = make_headroom_client(optimize=False)
    outcomes = outcome_spy(client)
    system = [{"type": "text", "text": _STYLE}]
    body = {
        "model": "claude-sonnet-4-5",
        "system": system,
        "tools": [dict(_ADDED_TOOL)],
        "messages": before,
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }
    resp = compress(client, body)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    forwarded = out["body"]["system"]
    assert len(forwarded) > 1, "the steering block was not appended"
    original = tok.count_messages([{"role": "system", "content": system}])
    sent = tok.count_messages([{"role": "system", "content": forwarded}])
    trimmed = tok.count_messages([{"role": "system", "content": forwarded[:1]}])
    steering = sent - trimmed
    assert 0 < removed - growth < steering, "steering must exceed the unspent tool saving"
    expected = removed + original - sent - growth
    assert expected > 0
    outcome = outcomes[-1]
    assert headline_tokens_saved(outcome.tokens_saved, outcome.tags) == expected
    assert out["tokens_saved"] + out["tool_tokens_saved"] == expected


class _FoldMessagesGrowSystem:
    name = savings_source = "fold_grow"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.messages = [{**m, "content": "folded"} for m in ctx.messages]
        ctx.system = [{**block, "text": block["text"] + "Be brief."} for block in ctx.system]


class _FoldMessagesOnly:
    name = savings_source = "fold_only"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.messages = [{**m, "content": "folded"} for m in ctx.messages]


_RESIDENT_TOOL = {
    "name": "lookup",
    "description": "Look a record up by its id. Returns the record as JSON.",
    "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}},
}


def _trim_tools(ctx: Any) -> None:
    ctx.tools = [
        {**t, "description": "Look a record up by its id."} if t.get("name") == "lookup" else t
        for t in ctx.tools
    ]


class _TrimToolOnly:
    """A schema trim smaller than the steering block; system and messages kept."""

    name = savings_source = "tool_trim"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        _trim_tools(ctx)


class _DropToolsOnly:
    name = savings_source = "tool_drop"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.tools = []


class _AddToolOnly:
    name = savings_source = "tool_add"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.tools = [*(ctx.tools or []), dict(_ADDED_TOOL)]


class _GrowMessagesOnly:
    name = savings_source = "message_growth"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.messages = [*ctx.messages, {"role": "user", "content": "Answer briefly."}]


class _ShortenSystemTrimTool(_ShortenSystem):
    name = savings_source = "system_tool_trim"

    def on_request(self, ctx: Any) -> None:
        super().on_request(ctx)
        _trim_tools(ctx)


class _FoldMessagesTrimTool:
    name = savings_source = "fold_tool_trim"
    stream_safe = True

    def on_request(self, ctx: Any) -> None:
        ctx.messages = [{**m, "content": "folded"} for m in ctx.messages]
        _trim_tools(ctx)


@pytest.mark.parametrize(
    ("hook", "long_messages"),
    [
        (_ShortenSystem, True),
        (_FoldMessagesGrowSystem, True),
        (_FoldMessagesOnly, True),
        (_TrimToolOnly, False),
        (_DropToolsOnly, False),
        (_AddToolOnly, False),
        (_GrowMessagesOnly, False),
        (_ShortenSystemTrimTool, False),
        (_FoldMessagesTrimTool, True),
    ],
    ids=[
        "system-cut",
        "system-growth",
        "message-fold",
        "tool-trim",
        "tool-drop",
        "tool-add",
        "message-growth",
        "system-cut-tool-trim",
        "message-fold-tool-trim",
    ],
)
def test_steering_is_in_the_forwarded_token_count_and_ratio(
    make_headroom_client, monkeypatch, hook, long_messages
) -> None:
    """The steering block the gateway appends is forwarded on every hook turn,
    so ``tokens_after`` and the compression ratio count it, not only the
    saving, whatever the hook changed: the system prompt, the messages, the
    tools, or a combination. A saving smaller than the block reports zero."""
    from headroom.proxy.turn_hooks import clear_turn_hooks
    from headroom.tokenizers import get_tokenizer

    monkeypatch.setenv("HEADROOM_VERBOSITY_LEVEL", "2")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    system = [{"type": "text", "text": _STYLE, "cache_control": {"type": "ephemeral"}}]
    body = {
        "model": "claude-sonnet-4-5",
        "system": system,
        "tools": [dict(_RESIDENT_TOOL)],
        "messages": [{"role": "user", "content": _LONG if long_messages else "hi"}],
        "gateway": {"can_redrive": False, "can_relay_response": False},
    }

    def _out(shaper: str) -> dict[str, Any]:
        clear_turn_hooks()
        monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", shaper)
        register_turn_hook(hook())
        resp = compress(make_headroom_client(optimize=False), json.loads(json.dumps(body)))
        assert resp.status_code == 200, resp.text
        return resp.json()

    plain, shaped = _out("0"), _out("1")
    forwarded = shaped["body"]["system"]
    assert len(forwarded) > 1, "the steering block was not appended"
    count = get_tokenizer("claude-sonnet-4-5").count_messages
    steering = count([{"role": "system", "content": forwarded}]) - count(
        [{"role": "system", "content": forwarded[:1]}]
    )
    assert steering > 0
    assert shaped["tokens_before"] == plain["tokens_before"]
    assert shaped["tokens_after"] == plain["tokens_after"] + steering
    assert shaped["compression_ratio"] == shaped["tokens_after"] / shaped["tokens_before"]

    def _headline(out: dict[str, Any]) -> int:
        return int(out["tokens_saved"]) + int(out["tool_tokens_saved"])

    assert _headline(shaped) == max(0, _headline(plain) - steering)
