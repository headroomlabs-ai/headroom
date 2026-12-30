from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from headroom.proxy.handlers.openai import (
    OpenAIHandlerMixin,
    _compact_openai_responses_tools,
)
from headroom.proxy.output_verbosity_policy import STEERING_SENTINEL, STEERING_SUFFIX
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    ContentRouterConfig,
    _estimate_tokens,
)


def test_openai_tool_schema_compaction_preserves_invocation_shape() -> None:
    verbose = " ".join(["Use this tool to read a file from the workspace."] * 40)
    payload = {
        "tools": [
            {
                "type": "function",
                "name": "read_file",
                "title": "Read File",
                "description": verbose,
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "title": "ReadFileParameters",
                    "type": "object",
                    "properties": {
                        "path": {
                            "title": "Path",
                            "type": "string",
                            "description": verbose,
                            "examples": ["src/main.py"],
                        }
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            }
        ]
    }

    compacted, modified, before, after = _compact_openai_responses_tools(payload)

    assert modified is True
    assert after < before
    tool = compacted["tools"][0]
    assert tool["type"] == "function"
    assert tool["name"] == "read_file"
    assert "title" not in tool
    assert tool["parameters"]["type"] == "object"
    assert tool["parameters"]["required"] == ["path"]
    assert tool["parameters"]["additionalProperties"] is False
    assert tool["parameters"]["properties"]["path"]["type"] == "string"
    assert "examples" not in tool["parameters"]["properties"]["path"]
    assert tool["parameters"]["properties"]["path"]["description"] == " ".join(verbose.split())


def test_openai_tool_schema_compaction_preserves_property_named_title() -> None:
    """Issue #759: drop-key list must not strip property *names* under `properties`.

    Schema annotations like ``title: "ReadFileParameters"`` on a schema object
    are safe to drop.  But a tool that has a field literally called ``title``
    (or ``readOnly``, ``deprecated``, etc.) must survive compaction; removing
    it while leaving ``required: ["title"]`` produces an invalid strict schema
    that upstream (OpenAI / Codex) rejects.
    """
    payload = {
        "tools": [
            {
                "type": "function",
                "name": "eval",
                "description": "Evaluate cells.",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "title": "EvalParameters",
                    "type": "object",
                    "properties": {
                        "cells": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "title": "CellItem",
                                "properties": {
                                    "language": {"type": "string"},
                                    "code": {"type": "string"},
                                    "title": {"type": "string"},
                                },
                                "required": ["language", "code", "title"],
                            },
                        }
                    },
                    "required": ["cells"],
                },
            }
        ]
    }

    compacted, modified, before, after = _compact_openai_responses_tools(payload)

    assert modified is True
    assert after < before

    params = compacted["tools"][0]["parameters"]
    # Schema-level annotations are still dropped.
    assert "title" not in params
    assert "$schema" not in params

    items = params["properties"]["cells"]["items"]
    # "title" as a JSON Schema annotation on the items object is dropped.
    assert "title" not in items
    # "title" as a *property name* inside properties must be preserved.
    assert "title" in items["properties"], (
        "property named 'title' was incorrectly stripped by compaction"
    )
    assert items["required"] == ["language", "code", "title"]


def test_openai_tool_schema_compaction_is_deterministic() -> None:
    payload = {
        "tools": [
            {
                "type": "function",
                "name": "mcp__serena__",
                "description": "  Semantic code tools.\n\nUse for symbol-aware edits.  ",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "$comment": "annotation only",
                    "type": "object",
                    "properties": {
                        "name_path_pattern": {
                            "type": "string",
                            "description": "  Name path to match.\nKeeps full semantics. ",
                            "examples": ["Foo/bar"],
                        }
                    },
                    "required": ["name_path_pattern"],
                    "additionalProperties": False,
                },
            }
        ]
    }

    first, first_modified, first_before, first_after = _compact_openai_responses_tools(payload)
    second, second_modified, second_before, second_after = _compact_openai_responses_tools(payload)

    assert first_modified is True
    assert second_modified is True
    assert first_before == second_before
    assert first_after == second_after
    assert first == second
    assert first["tools"][0]["description"] == ("Semantic code tools. Use for symbol-aware edits.")
    prop = first["tools"][0]["parameters"]["properties"]["name_path_pattern"]
    assert prop["description"] == "Name path to match. Keeps full semantics."
    assert prop["type"] == "string"
    assert "examples" not in prop


class _StubTokenizer:
    def count_text(self, text: str) -> int:
        return len(text.split())


class _StubProvider:
    def get_token_counter(self, model: str) -> _StubTokenizer:
        del model
        return _StubTokenizer()


class _StubPipeline:
    def __init__(self, router: ContentRouter):
        self.transforms = [router]


class _HandlerHarness(OpenAIHandlerMixin):
    """Minimal subclass exposing just the deps the unit-extraction path
    actually reads. The full HeadroomProxy ctor wires dozens of unrelated
    services; this keeps the test focused on the gate behavior."""

    def __init__(self, router: ContentRouter):
        self.openai_pipeline: Any = _StubPipeline(router)
        self.openai_provider: Any = _StubProvider()


def test_codex_input_list_payload_reaches_router_without_skip() -> None:
    """Codex's Responses payload uses `input=[...]` with no `messages` key.
    The compression gate must accept either field as the items source —
    otherwise the entire payload is silently passed through uncompressed,
    which is the exact production bug surfaced in proxy.log analysis."""

    router = ContentRouter(ContentRouterConfig())
    handler = _HandlerHarness(router)

    long_output = " ".join(["compressible"] * 200)
    payload: dict[str, Any] = {
        "type": "response.create",
        "model": "gpt-5.5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": long_output,
            }
        ],
        # Note: no `messages` key at all — Codex doesn't send one.
    }

    updated, modified, _saved, _transforms, _units_by_cat, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5.5",
            request_id="hr_codex_test_0001",
        )
    )

    # The gate must NOT have skipped the payload. If it had, `updated`
    # would be the input payload identity-passed through with
    # modified=False — but the deepcopy + splice always returns a new
    # dict object when the path executes.
    assert updated is not payload, "Codex-shape payload was skipped at the input/messages gate"
    # Whether or not Kompress actually compresses 200 repeated words is
    # not the point of this test; the point is that we *entered* the
    # extraction loop. Modified may be True or False depending on
    # Kompress availability in CI, so we only assert non-skip semantics.
    assert isinstance(modified, bool)


def test_codex_payload_with_only_messages_field_also_reaches_router() -> None:
    """The Anthropic-style shape (messages=list, no input) must also
    flow. This is the reverse of the Codex case and guards against a
    future regression that swings the gate too far the other way."""

    router = ContentRouter(ContentRouterConfig())
    handler = _HandlerHarness(router)

    payload: dict[str, Any] = {
        "type": "response.create",
        "model": "gpt-5.5",
        "messages": [
            {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": " ".join(["compressible"] * 200),
            }
        ],
    }

    updated, _modified, _saved, _transforms, _units_by_cat, _chain, _attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5.5",
            request_id="hr_codex_test_0002",
        )
    )

    assert updated is not payload, "messages-shape payload was skipped at the gate"


def test_compression_pass_debug_logs_are_suppressed(caplog) -> None:
    """Compression passes must not log per-pass payload events at INFO.

    Re-entrant Codex websocket passes share one `request_id`; three passes
    over two distinct payloads must emit no ``event=codex_compression_*``
    records, which would carry request content.
    """

    import logging as _logging

    router = ContentRouter(ContentRouterConfig())
    handler = _HandlerHarness(router)

    payload_a: dict[str, Any] = {
        "type": "response.create",
        "model": "gpt-5.5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": " ".join(["alpha"] * 200),
            }
        ],
    }
    payload_b: dict[str, Any] = {
        "type": "response.create",
        "model": "gpt-5.5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": " ".join(["bravo"] * 200),
            }
        ],
    }

    caplog.set_level(_logging.INFO, logger="headroom.proxy")
    handler._compress_openai_responses_payload(
        payload_a, model="gpt-5.5", request_id="hr_shared_request"
    )
    handler._compress_openai_responses_payload(
        payload_b, model="gpt-5.5", request_id="hr_shared_request"
    )
    # A repeat of the first payload, as a re-entrant pass would send.
    handler._compress_openai_responses_payload(
        payload_a, model="gpt-5.5", request_id="hr_shared_request"
    )

    assert not any("event=codex_compression_" in record.getMessage() for record in caplog.records)


def test_codex_payload_without_either_field_is_skipped() -> None:
    """The gate must still reject malformed payloads — `input` and
    `messages` both absent (or non-list) is the genuine skip condition."""

    router = ContentRouter(ContentRouterConfig())
    handler = _HandlerHarness(router)

    payload: dict[str, Any] = {
        "type": "response.create",
        "model": "gpt-5.5",
        # No input, no messages — genuinely nothing to compress.
    }

    updated, modified, saved, transforms, units_by_cat, chain, attempted = (
        handler._compress_openai_responses_live_text_units_with_router(
            payload,
            model="gpt-5.5",
            request_id="hr_codex_test_0003",
        )
    )

    assert updated is payload
    assert modified is False
    assert units_by_cat == {}
    assert chain == []
    assert attempted == 0
    assert saved == 0
    assert transforms == []


def test_content_router_retries_kompress_when_structured_strategy_noops(monkeypatch) -> None:
    router = ContentRouter(ContentRouterConfig(enable_smart_crusher=True))
    content = " ".join("x" for _ in range(200))

    class NoopCrusher:
        def crush(self, value: str, query: str = "", bias: float = 1.0):
            return SimpleNamespace(compressed=value)

    monkeypatch.setattr(router, "_get_smart_crusher", lambda: NoopCrusher())
    monkeypatch.setattr(
        router,
        "_try_ml_compressor",
        lambda value, context, question=None: ("short summary", 2),
    )

    compressed, compressed_tokens, strategy_chain, _reversible = router._apply_strategy_to_content(
        content,
        CompressionStrategy.SMART_CRUSHER,
        context="",
    )

    assert compressed == "short summary"
    # Measured with the router's estimator, the unit of the strategy result.
    assert compressed_tokens == _estimate_tokens("short summary")
    # The fallback chain must record both strategies it tried.
    assert strategy_chain == ["smart_crusher", "kompress"]


def test_responses_turn_hook_message_fold_is_applied_and_counted() -> None:
    """On the Responses path a turn hook may fold the `input` items (in place),
    not just tools. The fold must be written back to the outbound payload AND its
    token saving added to tokens_saved — before, this path only wrote tools back,
    so a message fold was silently dropped and uncounted."""
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class FoldInput:
        name = "fold_input"

        def on_request(self, ctx: Any) -> None:
            # Fold a big function_call_output IN PLACE (mutate the dict; identity
            # of ctx.messages is unchanged) — the case an identity gate would miss.
            for item in ctx.messages:
                if isinstance(item, dict) and isinstance(item.get("output"), str):
                    item["output"] = "folded"

    router = ContentRouter(ContentRouterConfig())
    handler = _HandlerHarness(router)
    payload: dict[str, Any] = {
        "type": "response.create",
        "model": "gpt-5.5",
        "input": [
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": " ".join(["compressible"] * 300),
            }
        ],
    }

    clear_turn_hooks()
    register_turn_hook(FoldInput())
    try:
        working, _modified, tokens_saved, *_ = handler._compress_openai_responses_payload(
            payload, model="gpt-5.5", request_id="hr_test"
        )
    finally:
        clear_turn_hooks()

    assert working["input"][0]["output"] == "folded"  # fold applied to the outbound payload
    assert tokens_saved > 0  # ...and the message-fold saving is counted
    assert payload["input"][0]["output"] != "folded"  # original untouched (deep-copied)


def _verbose_shell_tools() -> list[dict[str, Any]]:
    verbose = " ".join(["Runs a shell command in the workspace.\n"] * 30)
    return [
        {
            "type": "function",
            "name": "shell",
            "description": verbose,
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }
    ]


def test_codex_tool_schemas_are_forwarded_byte_identical() -> None:
    """Codex's instructions+tools prefix is the one OpenAI keeps cached across
    sessions; a compacted schema forfeits that hit on every first request
    (12,288 cached tokens direct vs 0 compacted, measured on gpt-6.1-sol)."""
    tools = _verbose_shell_tools()
    payload: dict[str, Any] = {"model": "gpt-5.5", "tools": tools, "input": []}
    handler = _HandlerHarness(ContentRouter(ContentRouterConfig()))

    codex, _, codex_saved, codex_transforms, *_ = handler._compress_openai_responses_payload(
        payload, model="gpt-5.5", request_id="hr_codex", client="codex", keep_tool_schemas=True
    )
    other, _, _, other_transforms, *_ = handler._compress_openai_responses_payload(
        payload, model="gpt-5.5", request_id="hr_other", client="codex"
    )

    assert codex["tools"] == tools
    assert "openai:responses:tool_schema_compaction" not in codex_transforms
    assert codex_saved == 0
    # A caller only stamped codex (not identified) keeps the compaction.
    assert other["tools"] != tools
    assert "openai:responses:tool_schema_compaction" in other_transforms


def test_tool_desc_max_chars_opt_in_still_truncates_codex_descriptions(monkeypatch) -> None:
    """HEADROOM_TOOL_DESC_MAX_CHARS is an explicit operator opt-in, so it wins
    over keeping Codex schemas; the default (0, off) leaves them byte-identical."""
    from headroom.proxy import tool_schema_compaction

    tools = _verbose_shell_tools()
    payload: dict[str, Any] = {"model": "gpt-5.5", "tools": tools, "input": []}
    handler = _HandlerHarness(ContentRouter(ContentRouterConfig()))

    def _codex_tools() -> tuple[list[dict[str, Any]], list[str]]:
        working, _, _, transforms, *_ = handler._compress_openai_responses_payload(
            payload, model="gpt-5.5", request_id="hr_codex", client="codex", keep_tool_schemas=True
        )
        return working["tools"], transforms

    monkeypatch.setattr(tool_schema_compaction, "_TOOL_DESC_MAX_CHARS", 0)
    default_tools, default_transforms = _codex_tools()
    assert default_tools == tools
    assert "openai:responses:tool_desc_compaction" not in default_transforms

    monkeypatch.setattr(tool_schema_compaction, "_TOOL_DESC_MAX_CHARS", 80)
    capped_tools, capped_transforms = _codex_tools()
    assert len(capped_tools[0]["description"]) < len(tools[0]["description"])
    assert "openai:responses:tool_desc_compaction" in capped_transforms


def _rewrite_system_on(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class ShortenSystem:
        name = "shorten_system"

        def on_request(self, ctx: Any) -> None:
            ctx.system = "short"

    handler = _HandlerHarness(ContentRouter(ContentRouterConfig()))
    clear_turn_hooks()
    register_turn_hook(ShortenSystem())
    try:
        working, _modified, tokens_saved, *_ = handler._compress_openai_responses_payload(
            payload, model="gpt-5.5", request_id="hr_test"
        )
    finally:
        clear_turn_hooks()
    return working, tokens_saved


def test_responses_hook_rewrites_instructions_without_booking_it_as_a_message_fold() -> None:
    payload: dict[str, Any] = {
        "model": "gpt-5.5",
        "instructions": "a long system prompt " * 40,
        "input": [{"role": "user", "content": "hi"}],
    }
    working, tokens_saved = _rewrite_system_on(payload)
    assert working["instructions"] == "short"
    assert tokens_saved == 0
    assert payload["instructions"] != "short"


def test_responses_hook_rewrites_a_leading_developer_item() -> None:
    payload: dict[str, Any] = {
        "model": "gpt-5.5",
        "input": [
            {"role": "developer", "content": "a long system prompt " * 40},
            {"role": "user", "content": "hi"},
        ],
    }
    working, tokens_saved = _rewrite_system_on(payload)
    assert working["input"][0]["content"] == "short"
    assert working["input"][1]["content"] == "hi"
    assert tokens_saved == 0


def _run_system_hook(
    hook: Any, payload: dict[str, Any], *, proxy_steering: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class Hook:
        name = "system_hook"
        on_request = staticmethod(hook)

    handler = _HandlerHarness(ContentRouter(ContentRouterConfig()))
    tags: dict[str, Any] = {}
    clear_turn_hooks()
    register_turn_hook(Hook())
    try:
        working, *_ = handler._compress_openai_responses_payload(
            payload,
            model="gpt-5.5",
            request_id="hr_test",
            savings_tags=tags,
            proxy_steering=proxy_steering,
        )
    finally:
        clear_turn_hooks()
    return working, tags


LONG_SYSTEM = "a long system prompt " * 40
_STEERING = f"{STEERING_SENTINEL}x{STEERING_SUFFIX}"


def test_an_in_place_edit_of_a_list_prompt_is_booked_once() -> None:
    from headroom.proxy.savings_attribution import from_tags

    def edit(ctx: Any) -> None:
        ctx.system[0]["text"] = "short"

    working, tags = _run_system_hook(
        edit,
        {
            "model": "gpt-5.5",
            "input": [
                {"role": "developer", "content": [{"type": "input_text", "text": LONG_SYSTEM}]},
                {"role": "user", "content": "hi"},
            ],
        },
    )
    assert working["input"][0]["content"][0]["text"] == "short"
    assert tags["turn_hook_system_saved_tokens"] > 0
    assert sum(r["tokens"] for r in from_tags(tags)) == tags["turn_hook_system_saved_tokens"]


def test_a_rewrite_reaches_the_item_after_another_hook_rebuilt_the_list() -> None:
    def rebuild_then_cut(ctx: Any) -> None:
        ctx.messages = [dict(m) for m in ctx.messages]
        ctx.system = "short"

    working, _ = _run_system_hook(
        rebuild_then_cut,
        {
            "model": "gpt-5.5",
            "input": [
                {"role": "developer", "content": LONG_SYSTEM},
                {"role": "user", "content": "hi"},
            ],
        },
    )
    assert working["input"][0]["content"] == "short"


def test_a_prompt_added_or_removed_by_a_hook_reaches_the_request() -> None:
    def add(ctx: Any) -> None:
        ctx.system = "added"

    def remove(ctx: Any) -> None:
        ctx.system = None

    user = {"role": "user", "content": "hi"}
    added, _ = _run_system_hook(add, {"model": "gpt-5.5", "input": [user]})
    assert added["instructions"] == "added"
    removed, _ = _run_system_hook(
        remove,
        {"model": "gpt-5.5", "input": [{"role": "developer", "content": LONG_SYSTEM}, user]},
    )
    assert removed["input"] == [user]


def test_steering_only_instructions_and_a_continuation_s_note_are_not_the_prompt() -> None:
    seen: list[Any] = []

    def look(ctx: Any) -> None:
        seen.append(ctx.system)

    user = {"role": "user", "content": "hi"}
    item = {"role": "developer", "content": "the real prompt"}
    _run_system_hook(
        look,
        {"model": "gpt-5.5", "instructions": _STEERING, "input": [item, user]},
        proxy_steering=True,
    )
    _run_system_hook(look, {"model": "gpt-5.5", "previous_response_id": "r", "input": [item, user]})
    assert seen == ["the real prompt", None]


def test_a_hook_replacing_steering_only_instructions_keeps_the_steering() -> None:
    def replace(ctx: Any) -> None:
        assert ctx.system is None
        ctx.system = "be concise"

    def clear(ctx: Any) -> None:
        ctx.system = None

    steering = _STEERING
    payload = {
        "model": "gpt-5.5",
        "instructions": steering,
        "input": [{"role": "user", "content": "hi"}],
    }
    replaced, _ = _run_system_hook(replace, copy.deepcopy(payload), proxy_steering=True)
    assert replaced["instructions"] == f"be concise\n\n{steering}"
    cleared, _ = _run_system_hook(clear, copy.deepcopy(payload), proxy_steering=True)
    assert cleared["instructions"] == steering


def test_a_reordered_prompt_is_rewritten_in_place_and_a_lost_one_is_not_added() -> None:
    user = {"role": "user", "content": "hi"}
    item = {"role": "developer", "content": LONG_SYSTEM}

    def reorder(ctx: Any) -> None:
        ctx.messages = [{"role": "user", "content": "first"}, *ctx.messages]
        ctx.system = "new"

    def lose(ctx: Any) -> None:
        ctx.messages = [user]
        ctx.system = "new"

    reordered, _ = _run_system_hook(reorder, {"model": "gpt-5.5", "input": [item, user]})
    assert reordered["input"][1]["content"] == "new"
    assert "instructions" not in reordered
    lost, tags = _run_system_hook(lose, {"model": "gpt-5.5", "input": [item, user]})
    assert "instructions" not in lost
    assert "turn_hook_system_saved_tokens" not in tags
    # The prompt's removal is the message delta; the unsent rewrite books nothing.
    headline, ledger, _ = _responses_headline(lose, {"model": "gpt-5.5", "input": [item, user]})
    assert headline == ledger > 0


def test_system_growth_offsets_savings_from_later_stages() -> None:
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class Grow:
        name = "grow"

        def on_request(self, ctx: Any) -> None:
            ctx.system = "added words " * 400

    handler = _HandlerHarness(ContentRouter(ContentRouterConfig()))
    clear_turn_hooks()
    register_turn_hook(Grow())
    try:
        _, _, tokens_saved, *_ = handler._compress_openai_responses_payload(
            {"model": "gpt-5.5", "input": [{"role": "user", "content": "hi"}]},
            model="gpt-5.5",
            request_id="hr_test",
        )
    finally:
        clear_turn_hooks()
    assert tokens_saved == 0


def test_a_copy_added_by_a_hook_does_not_take_the_rewrite_from_the_original() -> None:
    def copy_then_rewrite(ctx: Any) -> None:
        ctx.messages = [dict(ctx.messages[0]), *ctx.messages]
        ctx.system = "new"

    working, _ = _run_system_hook(
        copy_then_rewrite,
        {
            "model": "gpt-5.5",
            "input": [
                {"role": "developer", "content": "old"},
                {"role": "user", "content": "hi"},
            ],
        },
    )
    assert [item["content"] for item in working["input"][:2]] == ["old", "new"]


def test_a_client_prompt_that_only_looks_like_ours_reaches_hooks() -> None:
    seen: list[Any] = []

    def look(ctx: Any) -> None:
        seen.append(ctx.system)

    prompt = "<headroom_policy>Keep citations</headroom_policy>"
    _run_system_hook(
        look,
        {"model": "gpt-5.5", "instructions": prompt, "input": [{"role": "user", "content": "hi"}]},
    )
    assert seen == [prompt]


def _responses_headline(
    hook: Any, payload: dict[str, Any], *, proxy_steering: bool = False
) -> tuple[int, int, dict[str, Any]]:
    """Run ``hook`` on the Responses path: the headline, the hook's ledger total
    and the outbound payload."""
    from headroom.proxy.savings_attribution import from_tags
    from headroom.proxy.tool_schema_savings_policy import headline_tokens_saved
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class Hook:
        name = savings_source = "system_hook"
        on_request = staticmethod(hook)

    handler = _HandlerHarness(ContentRouter(ContentRouterConfig()))
    tags: dict[str, Any] = {}
    clear_turn_hooks()
    register_turn_hook(Hook())
    try:
        working, _modified, tokens_saved, *_ = handler._compress_openai_responses_payload(
            payload,
            model="gpt-5.5",
            request_id="hr_test",
            savings_tags=tags,
            proxy_steering=proxy_steering,
        )
    finally:
        clear_turn_hooks()
    ledger = sum(e["tokens"] for e in from_tags(tags) if e["source"] == "system_hook")
    return headline_tokens_saved(tokens_saved, tags), ledger, working


@pytest.mark.parametrize("hook_system", ["Keep citations.", "Cite."])
def test_steering_appended_to_client_instructions_is_not_the_hooks_to_remove(
    monkeypatch, hook_system: str
) -> None:
    # The shaper has already appended its block to the client's instructions.
    # The hook sees only the client's text; handing that back unchanged forwards
    # the shaped instructions byte for byte and books nothing, and a real cut is
    # booked against the client's text with the block kept.
    from headroom.proxy.output_verbosity_policy import steering_text

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    monkeypatch.setenv("HEADROOM_VERBOSITY_LEVEL", "2")
    shaped = f"Keep citations.\n\n{steering_text(2)}"
    seen: list[Any] = []

    def hook(ctx: Any) -> None:
        seen.append(ctx.system)
        ctx.system = hook_system

    headline, ledger, working = _responses_headline(
        hook,
        {
            "model": "gpt-5.5",
            "instructions": shaped,
            "input": [{"role": "user", "content": "hi"}],
        },
        proxy_steering=True,
    )

    assert seen == ["Keep citations."]
    assert working["instructions"] == f"{hook_system}\n\n{steering_text(2)}"
    cut = len("Keep citations.".split()) - len(hook_system.split())
    assert (headline, ledger) == (cut, cut)


def test_a_client_authored_steering_block_is_the_hooks_to_replace() -> None:
    # Shaping is off, so a block at the tail of the instructions is the
    # client's own text: the hook sees all of it, and its replacement is
    # forwarded whole, with no block reattached.
    from headroom.proxy.output_verbosity_policy import steering_text

    client = f"Keep citations.\n\n{steering_text(2)}"
    seen: list[Any] = []

    def hook(ctx: Any) -> None:
        seen.append(ctx.system)
        ctx.system = "Cite."

    _headline, _ledger, working = _responses_headline(
        hook,
        {
            "model": "gpt-5.5",
            "instructions": client,
            "input": [{"role": "user", "content": "hi"}],
        },
    )

    assert seen == [client]
    assert working["instructions"] == "Cite."


@pytest.mark.parametrize("added_words", [600, 5])
def test_message_growth_is_netted_against_a_system_cut(added_words: int) -> None:
    # The hook shortens `instructions` and appends message text. With more text
    # added than cut the request grew, so nothing is booked; with less, the
    # headline is the difference. Either way it agrees with the hook ledger.
    def cut_and_grow(ctx: Any) -> None:
        ctx.system = "short"
        ctx.messages.append({"role": "user", "content": "added words " * added_words})

    headline, ledger, working = _responses_headline(
        cut_and_grow,
        {
            "model": "gpt-5.5",
            "instructions": LONG_SYSTEM,
            "input": [{"role": "user", "content": "hi"}],
        },
    )
    assert working["instructions"] == "short"
    assert (headline == 0) == (added_words == 600)
    assert headline == ledger


def _function_tool(name: str, words: int) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        # No trailing space: schema compaction would strip it and book that.
        "description": ("Look things up in the index. " * words).strip(),
        "parameters": {"type": "object", "properties": {}},
    }


@pytest.mark.parametrize("schema_words", [400, 5])
def test_undeferring_a_client_deferred_tool_is_charged_on_responses(schema_words: int) -> None:
    # Loading is unreadable on OpenAI, so a tool the client deferred is assumed
    # unbilled until the hook un-defers it: its schema is growth, netted against
    # the hook's fold. A large schema outweighs the fold; a small one does not.
    def fold_and_undefer(ctx: Any) -> None:
        ctx.messages[0]["output"] = "folded"
        for tool in ctx.tools:
            tool.pop("defer_loading", None)

    headline, ledger, working = _responses_headline(
        fold_and_undefer,
        {
            "model": "gpt-5.5",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "data " * 300}],
            "tools": [
                {"type": "tool_search"},
                {**_function_tool("later", schema_words), "defer_loading": True},
            ],
        },
    )
    assert "defer_loading" not in working["tools"][1]  # the hook did run
    assert headline == ledger
    assert (headline == 0) == (schema_words == 400)


def test_a_fold_larger_than_the_undeferred_schema_books_the_difference_on_responses() -> None:
    from headroom.proxy.handlers.openai import _json_debug_dumps

    def payload() -> dict[str, Any]:
        return {
            "model": "gpt-5.5",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "data " * 300}],
            "tools": [
                {"type": "tool_search"},
                {**_function_tool("later", 5), "defer_loading": True},
            ],
        }

    def fold(ctx: Any) -> None:
        ctx.messages[0]["output"] = "folded"

    def fold_and_undefer(ctx: Any) -> None:
        fold(ctx)
        for tool in ctx.tools:
            tool.pop("defer_loading", None)

    fold_only, _, _ = _responses_headline(fold, payload())
    headline, ledger, _ = _responses_headline(fold_and_undefer, payload())
    count = _StubProvider().get_token_counter("gpt-5.5").count_text
    search = {"type": "tool_search"}
    growth = count(_json_debug_dumps([search, _function_tool("later", 5)])) - count(
        _json_debug_dumps([search])
    )
    assert growth > 0
    assert headline == ledger == fold_only - growth


def test_a_tool_counter_failure_still_runs_the_hook_and_books_its_fold(monkeypatch) -> None:
    # The real counter raises whenever it sees the named tool schema, so every
    # tool measurement fails, the pre-hook one included. The hook must still
    # run and its fold be sent and booked; only the tool delta is left out.
    def count_text(_self: Any, text: str) -> int:
        if '"lookup"' in text:
            raise ValueError("tokenizer failed")
        return len(text.split())

    monkeypatch.setattr(_StubTokenizer, "count_text", count_text)

    def fold(ctx: Any) -> None:
        ctx.messages[0]["output"] = "folded"

    headline, ledger, working = _responses_headline(
        fold,
        {
            "model": "gpt-5.5",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "data " * 300}],
            "tools": [_function_tool("lookup", 5)],
        },
    )
    assert working["input"][0]["output"] == "folded"
    assert headline == ledger > 0


def test_undeferring_a_tool_nested_in_a_namespace_is_charged() -> None:
    # Codex ships MCP servers as namespace groups; the deferred tool is nested.
    def fold_and_undefer_nested(ctx: Any) -> None:
        ctx.messages[0]["output"] = "folded"
        for tool in ctx.tools[1]["tools"]:
            tool.pop("defer_loading", None)

    headline, ledger, working = _responses_headline(
        fold_and_undefer_nested,
        {
            "model": "gpt-5.5",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "data " * 300}],
            "tools": [
                {"type": "tool_search"},
                {
                    "type": "namespace",
                    "name": "mcp__srv",
                    "tools": [{**_function_tool("later", 400), "defer_loading": True}],
                },
            ],
        },
    )
    assert "defer_loading" not in working["tools"][1]["tools"][0]  # the hook did run
    assert headline == ledger == 0


def test_a_hook_editing_the_developer_item_through_messages_keeps_its_edit() -> None:
    # The hook leaves ctx.system alone and edits the leading developer item in
    # the message list. The system baseline must not move with that edit, or
    # the unchanged ctx.system reads as a rewrite and puts the old prompt back.
    def edit_through_messages(ctx: Any) -> None:
        ctx.messages[0]["content"][0]["text"] = "short"

    headline, ledger, working = _responses_headline(
        edit_through_messages,
        {
            "model": "gpt-5.5",
            "input": [
                {"role": "developer", "content": [{"type": "input_text", "text": LONG_SYSTEM}]},
                {"role": "user", "content": "hi"},
            ],
        },
    )
    assert working["input"][0]["content"][0]["text"] == "short"
    assert headline == ledger > 0


@pytest.mark.parametrize(
    ("alpha_deferred", "alpha_words", "beta_words", "charged"),
    [
        # Both deferred; the hook loads alpha's large one. Beta's, still
        # deferred, must not hide that alpha's is now billed.
        (True, 400, 400, True),
        # Alpha's is resident; the hook loads beta's small one. Only beta's is
        # growth: alpha's was billed before and after.
        (False, 400, 5, False),
    ],
)
def test_namespaces_sharing_a_tool_name_are_charged_apart(
    alpha_deferred: bool, alpha_words: int, beta_words: int, charged: bool
) -> None:
    loads = "alpha" if alpha_deferred else "beta"

    def fold_and_load(ctx: Any) -> None:
        ctx.messages[0]["output"] = "folded"
        for group in ctx.tools[1:]:
            if group["name"] == loads:
                group["tools"][0].pop("defer_loading", None)

    def group(name: str, words: int, deferred: bool) -> dict[str, Any]:
        tool = _function_tool("search", words)
        return {
            "type": "namespace",
            "name": name,
            "tools": [{**tool, "defer_loading": True} if deferred else tool],
        }

    headline, ledger, working = _responses_headline(
        fold_and_load,
        {
            "model": "gpt-5.5",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "data " * 300}],
            "tools": [
                {"type": "tool_search"},
                group("alpha", alpha_words, alpha_deferred),
                group("beta", beta_words, True),
            ],
        },
    )
    assert working["input"][0]["output"] == "folded"  # the hook did run
    assert headline == ledger
    assert (headline == 0) == charged


def test_a_developer_item_edited_through_messages_and_system_is_booked_once() -> None:
    # The hook shortens the developer item both ways. Only ctx.system is
    # forwarded, so the turn saves what the system-only edit saves, not twice.
    def payload() -> dict[str, Any]:
        return {
            "model": "gpt-5.5",
            "input": [
                {"role": "developer", "content": [{"type": "input_text", "text": LONG_SYSTEM}]},
                {"role": "user", "content": "hi"},
            ],
        }

    def system_only(ctx: Any) -> None:
        ctx.system = [{"type": "input_text", "text": "short"}]

    def both(ctx: Any) -> None:
        ctx.messages[0]["content"][0]["text"] = "short"
        system_only(ctx)

    control = _responses_headline(system_only, payload())
    headline, ledger, working = _responses_headline(both, payload())
    assert working == control[2]
    assert headline == ledger == control[0] == control[1] > 0
