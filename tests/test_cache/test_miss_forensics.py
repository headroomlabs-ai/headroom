"""Whole-cache-key miss forensics (#1309).

The provider keys its prompt cache per model on tools -> system -> messages;
``diagnose`` must name the first changed segment and never quote content.
"""

from __future__ import annotations

import contextvars
import copy
import json
import time

import pytest

from headroom.cache.miss_forensics import (
    MISS_CAUSES,
    RequestKeyFingerprint,
    claude_model_key,
    default_effort,
    diagnose,
    digest_messages,
    price_cache_write,
    stabilize_volatile_text,
)
from headroom.cache.prefix_tracker import (
    MISS_COLD_START,
    MISS_PREFIX_CHANGE,
    MISS_UNKNOWN,
    PrefixCacheTracker,
    SessionTrackerStore,
    cache_key_tools,
    segment_fingerprint,
)

SECRET = "the quarterly revenue figure is 4,201,337"


def _tool(name: str, *, deferred: bool = False, schema: dict | None = None) -> dict:
    tool = {
        "name": name,
        "description": f"{name} tool",
        "input_schema": schema or {"type": "object", "properties": {"q": {"type": "string"}}},
    }
    if deferred:
        tool["defer_loading"] = True
    return tool


def _fingerprints_size(obj) -> int:
    from headroom.cache.prefix_tracker import _fingerprints_bytes

    return _fingerprints_bytes((obj,))


def _body(**overrides) -> dict:
    body = {
        "model": "claude-sonnet-4-5",
        "system": [
            {"type": "text", "text": "You are a careful assistant."},
            {"type": "text", "text": SECRET, "cache_control": {"type": "ephemeral"}},
        ],
        "tools": [_tool("Read"), _tool("Edit"), _tool("WebSearch", deferred=True)],
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "ok"},
                    {"type": "text", "text": "next", "cache_control": {"type": "ephemeral"}},
                ],
            },
        ],
    }
    body.update(overrides)
    return body


def _fp(body: dict) -> RequestKeyFingerprint:
    return RequestKeyFingerprint.from_request(body, include_messages=True)


def _diagnose(prev: dict, cur: dict):
    return diagnose(_fp(prev), _fp(cur))


class TestFingerprint:
    def test_holds_no_content(self):
        fp = _fp(_body())
        dumped = json.dumps(fp, default=lambda o: o.__dict__ if hasattr(o, "__dict__") else str(o))
        assert SECRET not in dumped
        assert "careful assistant" not in dumped
        assert "hello" not in dumped
        # Structure that the diagnosis needs is kept.
        assert [t.name for t in fp.tools] == ["Read", "Edit", "WebSearch"]
        assert [t.deferred for t in fp.tools] == [False, False, True]
        assert fp.max_ttl() == "5m"
        assert fp.messages is not None and len(fp.messages) == 3

    def test_identical_requests_diagnose_unknown(self):
        cause = _diagnose(_body(), _body())
        assert cause.cause == "unknown"
        assert cause.segment is None
        assert cause.detail == ""
        assert cause.prefix_changed is False

    def test_moved_cache_control_marker_is_not_a_change(self):
        cur = _body()
        # Claude Code moves the breakpoint to the newest block every turn.
        del cur["messages"][2]["content"][1]["cache_control"]
        cur["messages"].append({"role": "assistant", "content": [{"type": "text", "text": "done"}]})
        cur["messages"].append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "more", "cache_control": {"type": "ephemeral"}}
                ],
            }
        )
        assert _diagnose(_body(), cur).cause == "unknown"

    def test_messages_segment_optional(self):
        fp = RequestKeyFingerprint.from_request(_body())
        assert fp.messages is None
        assert fp.keyed is True
        assert RequestKeyFingerprint().keyed is False

    def test_string_system_and_missing_segments(self):
        fp = RequestKeyFingerprint.from_request({"model": "m", "system": "plain"})
        assert len(fp.system) == 1
        assert fp.tools == ()
        assert fp.thinking.digest == ""
        assert fp.max_ttl() is None
        assert RequestKeyFingerprint.from_request(None).keyed is False


class TestCauses:
    def test_model_changed(self):
        cause = _diagnose(_body(), _body(model="claude-opus-4-1"))
        assert cause.cause == "model_changed"
        assert cause.segment == "model"
        assert cause.detail == "model:claude-sonnet-4-5->claude-opus-4-1"
        assert cause.prefix_changed is True

    def test_system_changed(self):
        cur = _body()
        cur["system"][1]["text"] = "the quarterly revenue figure is 9"
        cause = _diagnose(_body(), cur)
        assert cause.cause == "system_changed"
        assert cause.detail == "system[1]"
        assert "revenue" not in cause.detail

    def test_system_block_count_changed(self):
        cur = _body()
        cur["system"].append({"type": "text", "text": "extra"})
        cause = _diagnose(_body(), cur)
        assert cause.cause == "system_changed"
        assert cause.detail == "system:blocks:2->3"

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            ("Today is 2026-11-07.", "Today is 2026-11-08."),
            (
                "Now: 2026-11-08T10:00:00Z session",
                "Now: 2026-11-08T10:05:31Z session",
            ),
            (
                "sid=3f2504e0-4f89-11d3-9a0c-0305e82c3301",
                "sid=9b2f0d8e-7c1a-4e2b-8a6d-1f3e5c7b9a21",
            ),
            ("build 1762600000 ok", "build 1762600301 ok"),
            (
                "rev d41d8cd98f00b204e9800998ecf8427e",
                "rev 5d41402abc4b2a76b9719d911017c592",
            ),
        ],
    )
    def test_system_volatile(self, before: str, after: str):
        prev, cur = _body(), _body()
        prev["system"][0]["text"] = before
        cur["system"][0]["text"] = after
        cause = _diagnose(prev, cur)
        assert cause.cause == "system_volatile"
        assert cause.detail == "system[0]"
        assert cause.prefix_changed is True

    def test_volatile_and_real_edit_is_system_changed(self):
        prev, cur = _body(), _body()
        prev["system"][0]["text"] = "Today is 2026-11-07. Be brief."
        cur["system"][0]["text"] = "Today is 2026-11-08. Be verbose."
        assert _diagnose(prev, cur).cause == "system_changed"

    def test_stabilize_keeps_ordinary_numbers(self):
        assert stabilize_volatile_text("limit 4096 tokens") == "limit 4096 tokens"
        assert stabilize_volatile_text("at 2026-11-08T10:00:00Z") == "at \x00"

    def test_tools_added(self):
        cur = _body()
        cur["tools"].append(_tool("Bash"))
        cur["tools"].append(_tool("Grep"))
        cause = _diagnose(_body(), cur)
        assert cause.cause == "tools_added"
        assert cause.segment == "tools"
        assert cause.detail == "tool:Bash(+1)"

    def test_tools_added_from_none(self):
        prev = _body()
        del prev["tools"]
        cause = _diagnose(prev, _body())
        assert cause.cause == "tools_added"
        assert cause.detail == "tool:Read(+1)"

    def test_tools_removed(self):
        cur = _body()
        cur["tools"] = [t for t in cur["tools"] if t["name"] != "Edit"]
        cause = _diagnose(_body(), cur)
        assert cause.cause == "tools_removed"
        assert cause.detail == "tool:Edit"

    def test_tools_reordered(self):
        cur = _body()
        cur["tools"][0], cur["tools"][1] = cur["tools"][1], cur["tools"][0]
        cause = _diagnose(_body(), cur)
        assert cause.cause == "tools_reordered"
        assert cause.detail == "tool:Edit@1->0"

    def test_tool_defer_toggled(self):
        cur = _body()
        del cur["tools"][2]["defer_loading"]
        cause = _diagnose(_body(), cur)
        assert cause.cause == "tool_defer_toggled"
        assert cause.detail == "tool:WebSearch"

        cur = _body()
        cur["tools"][0]["defer_loading"] = True
        cause = _diagnose(_body(), cur)
        assert cause.cause == "tool_defer_toggled"
        assert cause.detail == "tool:Read"

    def test_deferred_tool_added_is_not_a_change(self):
        # ToolSearch appends every loaded tool still marked deferred; those
        # stay out of the prompt, so the key did not move (cache_key_tools).
        cur = _body()
        cur["tools"].append(_tool("Glob", deferred=True))
        assert _diagnose(_body(), cur).cause == "unknown"

    def test_tool_schema_changed(self):
        cur = _body()
        cur["tools"][1]["input_schema"]["properties"]["path"] = {"type": "string"}
        cause = _diagnose(_body(), cur)
        assert cause.cause == "tool_schema_changed"
        assert cause.detail == "tool:Edit"

    def test_tool_cache_control_marker_is_not_a_schema_change(self):
        cur = _body()
        cur["tools"][1]["cache_control"] = {"type": "ephemeral"}
        assert _diagnose(_body(), cur).cause == "unknown"

    def test_thinking_changed(self):
        cause = _diagnose(_body(), _body(thinking={"type": "enabled", "budget_tokens": 8192}))
        assert cause.cause == "thinking_changed"
        assert cause.segment == "thinking"
        assert cause.detail == "thinking:enabled/4096->enabled/8192"

        prev = _body()
        del prev["thinking"]
        cause = _diagnose(prev, _body(thinking={"type": "disabled"}))
        assert cause.detail == "thinking:off->disabled"

    def test_ttl_downgraded(self):
        prev = _body()
        prev["system"][1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
        cause = _diagnose(prev, _body())
        assert cause.cause == "ttl_downgraded"
        assert cause.segment == "ttl"
        assert cause.detail == "ttl:system[1]:1h->5m"
        # The bytes did not change: a downgrade explains the miss without
        # being a prefix change.
        assert cause.prefix_changed is False

    def test_one_checkpoint_downgraded_under_a_longer_one(self):
        """Each checkpoint's TTL is compared, not only the longest one."""

        def body(first_ttl: str) -> dict:
            b = _body()
            b["system"][1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
            b["messages"][0] = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "hello",
                        "cache_control": {"type": "ephemeral", "ttl": first_ttl},
                    }
                ],
            }
            b["messages"][1]["content"][0]["cache_control"] = {"type": "ephemeral", "ttl": "5m"}
            return b

        prev, cur = body("1h"), body("5m")
        assert _fp(prev).max_ttl() == _fp(cur).max_ttl() == "1h"
        cause = _diagnose(prev, cur)
        assert cause.cause == "ttl_downgraded"
        assert cause.segment == "ttl"
        assert cause.detail == "ttl:msg[0].block[0]:1h->5m"
        assert cause.prefix_changed is False
        # The same answer from the raw lists the tracker passes.
        raw = diagnose(
            RequestKeyFingerprint.from_request(prev),
            RequestKeyFingerprint.from_request(cur),
            previous_messages=prev["messages"],
            current_messages=cur["messages"],
        )
        assert (raw.cause, raw.detail) == (cause.cause, cause.detail)

    @staticmethod
    def _marked(name: str, ttl: str | None, **extra) -> dict:
        tool = {**_tool(name), **extra}
        if ttl:
            tool["cache_control"] = {"type": "ephemeral", "ttl": ttl}
        return tool

    def test_repeated_tool_names_keep_separate_checkpoints(self):
        """The second ``Read`` must not hide the first one's TTL."""

        def fp(first_read: str) -> RequestKeyFingerprint:
            tools = [
                self._marked("Other", "1h"),
                self._marked("Read", first_read),
                self._marked("Read", "5m"),
            ]
            return RequestKeyFingerprint.from_request(_body(tools=tools), deferred_tools_keyed=True)

        cause = diagnose(fp("1h"), fp("5m"))
        assert (cause.cause, cause.segment) == ("ttl_downgraded", "ttl")
        assert cause.detail == "ttl:tool:Read@1:1h->5m"
        assert diagnose(fp("5m"), fp("1h")).cause == "unknown"
        assert diagnose(fp("1h"), fp("1h")).cause == "unknown"

    def test_unkeyed_deferred_tool_does_not_shift_tool_checkpoints(self):
        def body(ttl: str, *leading: dict) -> dict:
            tools = [*leading, self._marked("Read", ttl), self._marked("Edit", "1h")]
            return _body(tools=tools)

        prev = body("1h")
        cur = body("5m", _tool("Read", deferred=True), _tool("Glob", deferred=True))
        cause = _diagnose(prev, cur)
        assert (cause.cause, cause.detail) == ("ttl_downgraded", "ttl:tool:Read@0:1h->5m")
        same = body("1h", _tool("Glob", deferred=True))
        assert _diagnose(prev, same).cause == "unknown"

    @pytest.mark.parametrize("grow", [True, False])
    def test_repeated_name_beside_an_eager_deferred_tool(self, grow: bool):
        """Deferred tools key the cache here, so this is an add, not a toggle."""
        one = [_tool("Read", deferred=True)]
        two = [*one, _tool("Read")]
        before, after = (one, two) if grow else (two, one)
        cause = diagnose(
            RequestKeyFingerprint.from_request(_body(tools=before), deferred_tools_keyed=True),
            RequestKeyFingerprint.from_request(_body(tools=after), deferred_tools_keyed=True),
        )
        assert cause.cause == ("tools_added" if grow else "tools_removed")
        assert cause.detail == "tool:Read"

    def test_reordered_repeated_name_reports_the_one_that_moved(self):
        prev = _body(tools=[_tool("Read"), _tool("Edit"), _tool("Read")])
        cur = _body(tools=[_tool("Read"), _tool("Read"), _tool("Edit")])
        cause = _diagnose(prev, cur)
        assert (cause.cause, cause.detail) == ("tools_reordered", "tool:Read@2->1")

    def test_ttl_upgrade_is_not_reported(self):
        cur = _body()
        cur["system"][1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
        assert _diagnose(_body(), cur).cause == "unknown"

    def test_history_shortened(self):
        cur = _body()
        cur["messages"] = cur["messages"][:1]
        cause = _diagnose(_body(), cur)
        assert cause.cause == "history_shortened"
        assert cause.segment == "messages"
        assert cause.detail == "msgs:3->1"

    def test_message_rewritten_names_block(self):
        cur = _body()
        cur["messages"][2]["content"][0]["content"] = "rewritten tool output"
        cause = _diagnose(_body(), cur)
        assert cause.cause == "message_rewritten"
        assert cause.detail == "msg[2]/user:block[0].tool_result"
        assert "rewritten" not in cause.detail

    def test_message_rewritten_block_count(self):
        cur = _body()
        cur["messages"][2]["content"].append({"type": "text", "text": "late"})
        assert _diagnose(_body(), cur).detail == "msg[2]/user:blocks:2->3"

    def test_message_role_swapped(self):
        cur = _body()
        cur["messages"][1]["role"] = "user"
        assert _diagnose(_body(), cur).detail == "msg[1]:role:assistant->user"

    def test_string_vs_block_content_is_equal(self):
        cur = _body()
        cur["messages"][0]["content"] = [{"type": "text", "text": "hello"}]
        assert _diagnose(_body(), cur).cause == "unknown"

    def test_appended_turn_is_not_a_change(self):
        cur = _body()
        cur["messages"].append({"role": "assistant", "content": "ok"})
        assert _diagnose(_body(), cur).cause == "unknown"

    def test_first_segment_in_key_order_wins(self):
        # Anthropic's cache hierarchy is tools -> system -> messages; speed
        # invalidates system and messages, tool_choice / thinking /
        # output_config the message level.
        cur = _body(model="claude-opus-4-1", tool_choice={"type": "any"}, speed="fast")
        cur["tools"].append(_tool("Bash"))
        cur["system"][0]["text"] = "You are a terse assistant."
        cur["messages"] = cur["messages"][:1]
        assert _diagnose(_body(), cur).cause == "model_changed"
        cur["model"] = _body()["model"]
        assert _diagnose(_body(), cur).cause == "tools_added"
        cur["tools"] = _body()["tools"]
        assert _diagnose(_body(), cur).cause == "speed_changed"
        del cur["speed"]
        assert _diagnose(_body(), cur).cause == "system_changed"
        cur["system"] = _body()["system"]
        assert _diagnose(_body(), cur).cause == "tool_choice_changed"
        del cur["tool_choice"]
        assert _diagnose(_body(), cur).cause == "history_shortened"

    def test_duplicate_tool_name_added_does_not_raise(self):
        # [A, B] -> [A, B, B]: no new name, so a set-based diff saw nothing
        # added or removed and a strict zip over the names raised ValueError.
        prev = _body(tools=[_tool("Read"), _tool("Edit")])
        cur = _body(tools=[_tool("Read"), _tool("Edit"), _tool("Edit")])
        cause = _diagnose(prev, cur)
        assert cause.cause == "tools_added"
        assert cause.detail == "tool:Edit"
        assert _diagnose(cur, prev).cause == "tools_removed"

    def test_duplicate_tool_names_reordered(self):
        prev = _body(tools=[_tool("Edit"), _tool("Read"), _tool("Edit")])
        cur = _body(tools=[_tool("Read"), _tool("Edit"), _tool("Edit")])
        cause = _diagnose(prev, cur)
        assert cause.cause == "tools_reordered"
        assert cause.detail == "tool:Read@1->0"

    def test_deferred_tool_added_counts_where_deferred_tools_key_the_cache(self):
        # Third-party upstreams and translating backends get deferred tools
        # eagerly, so a ToolSearch load does change the provider's key there.
        cur = _body()
        cur["tools"].append(_tool("Glob", deferred=True))
        prev_fp = RequestKeyFingerprint.from_request(
            _body(), include_messages=True, deferred_tools_keyed=True
        )
        cur_fp = RequestKeyFingerprint.from_request(
            cur, include_messages=True, deferred_tools_keyed=True
        )
        cause = diagnose(prev_fp, cur_fp)
        assert cause.cause == "tools_added"
        assert cause.detail == "tool:Glob"
        # A defer flag that never reaches the prompt is not a key change there.
        flipped = _body()
        del flipped["tools"][2]["defer_loading"]
        flipped_fp = RequestKeyFingerprint.from_request(
            flipped, include_messages=True, deferred_tools_keyed=True
        )
        assert diagnose(prev_fp, flipped_fp).cause == "unknown"

    def test_tool_choice_changed(self):
        cause = _diagnose(_body(), _body(tool_choice={"type": "tool", "name": "Read"}))
        assert cause.cause == "tool_choice_changed"
        assert cause.segment == "tool_choice"
        assert cause.detail == "tool_choice:unset->tool/Read"
        assert cause.prefix_changed is True

    def test_output_config_changed(self):
        cause = _diagnose(
            _body(output_config={"effort": "medium"}), _body(output_config={"effort": "low"})
        )
        assert cause.cause == "output_config_changed"
        assert cause.segment == "output_config"
        assert cause.detail == "output_config:effort:medium->low"
        schema = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
        assert _diagnose(_body(), _body(output_config=schema)).detail == "output_config"

    @pytest.mark.parametrize(
        ("model", "default", "other"),
        [
            ("claude-opus-5-5", "medium", "high"),
            ("us.anthropic.claude-haiku-5-5-20261101-v1:0", "medium", "high"),
            ("claude-sonnet-5-5", "high", "medium"),
            ("claude-opus-4-8", "high", "medium"),
        ],
    )
    def test_explicit_default_effort_equals_omitting_it(self, model, default, other):
        # "Setting effort explicitly to the model's default is equivalent to
        # omitting it and does not invalidate" (prompt caching docs).
        omitted = _body(model=model)
        explicit = _body(model=model, output_config={"effort": default})
        assert _diagnose(omitted, explicit).cause == "unknown"
        assert _diagnose(explicit, omitted).cause == "unknown"
        cause = _diagnose(explicit, _body(model=model, output_config={"effort": other}))
        assert cause.cause == "output_config_changed"
        assert cause.detail == f"output_config:effort:unset->{other}"
        # Other output_config keys still count with the default effort dropped.
        schema = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
        with_default = {**schema, "effort": default}
        assert (
            _diagnose(
                _body(model=model, output_config=schema),
                _body(model=model, output_config=with_default),
            ).cause
            == "unknown"
        )

    def test_speed_changed(self):
        cause = _diagnose(_body(), _body(speed="fast"))
        assert cause.cause == "speed_changed"
        assert cause.segment == "speed"
        assert cause.detail == "speed:standard->fast"
        assert cause.prefix_changed is True
        assert _diagnose(_body(speed="fast"), _body()).detail == "speed:fast->standard"
        # Omitted speed is standard speed.
        assert _diagnose(_body(), _body(speed="standard")).cause == "unknown"

    def test_speed_change_keeps_the_tools_cache_so_tools_win(self):
        cur = _body(speed="fast")
        cur["tools"].append(_tool("Bash"))
        assert _diagnose(_body(), cur).cause == "tools_added"

    def test_client_strings_are_capped_and_printable(self):
        cur = _body()
        cur["tools"].append(_tool("Evil\x1b[2J\n" + "x" * 500))
        cause = _diagnose(_body(), cur)
        assert cause.cause == "tools_added"
        assert len(cause.detail) <= 128
        assert cause.detail.isprintable()
        assert cause.detail.startswith("tool:Evil?[2J?x")

    def test_every_cause_is_in_the_literal_set(self):
        assert MISS_CAUSES >= {
            "model_changed",
            "system_volatile",
            "system_changed",
            "tools_added",
            "tools_removed",
            "tools_reordered",
            "tool_defer_toggled",
            "tool_schema_changed",
            "speed_changed",
            "tool_choice_changed",
            "thinking_changed",
            "output_config_changed",
            "ttl_downgraded",
            "history_shortened",
            "message_rewritten",
            "images_added",
            "images_removed",
            "unknown",
        }


class TestDiagnoseInputs:
    def test_messages_from_raw_lists(self):
        prev = RequestKeyFingerprint.from_request(_body())
        cur = RequestKeyFingerprint.from_request(_body())
        cause = diagnose(
            prev,
            cur,
            previous_messages=_body()["messages"],
            current_messages=_body()["messages"][:2],
        )
        assert cause.cause == "history_shortened"

    def test_messages_only_when_no_fingerprints(self):
        prev_messages = _body()["messages"]
        cause = diagnose(
            None, None, previous_messages=prev_messages, current_messages=prev_messages
        )
        assert cause.cause == "unknown"
        cur_messages = _body()["messages"]
        cur_messages[0]["content"] = "changed"
        cause = diagnose(None, None, previous_messages=prev_messages, current_messages=cur_messages)
        assert cause.cause == "message_rewritten"
        assert cause.detail == "msg[0]/user:block[0].text"

    def test_earlier_segment_cause_skips_message_hashing(self, monkeypatch: pytest.MonkeyPatch):
        """A changed tool explains the miss before any message is hashed."""
        import headroom.cache.miss_forensics as mf

        image = {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "A" * 1_000_000},
        }
        messages = _body()["messages"] + [{"role": "user", "content": [image]}]
        prev = RequestKeyFingerprint.from_request(_body())
        cur = RequestKeyFingerprint.from_request(_body(tools=[_tool("Read"), _tool("Bash")]))
        hashed: list[object] = []
        real = mf._short_hash
        monkeypatch.setattr(mf, "_short_hash", lambda v: hashed.append(v) or real(v))
        cause = diagnose(
            prev,
            cur,
            previous_messages=messages,
            current_messages=[*messages, {"role": "user", "content": "next"}],
        )
        assert cause.segment == "tools"
        assert hashed == []

    def test_raw_messages_hash_only_the_first_difference(self, monkeypatch: pytest.MonkeyPatch):
        import headroom.cache.miss_forensics as mf

        prev_messages = _body()["messages"]
        cur_messages = _body()["messages"]
        cur_messages[2]["content"][0]["text"] = "changed"
        hashed: list[object] = []
        real = mf._short_hash
        monkeypatch.setattr(mf, "_short_hash", lambda v: hashed.append(v) or real(v))
        cause = diagnose(None, None, previous_messages=prev_messages, current_messages=cur_messages)
        digested = len(hashed)
        assert cause.cause == "message_rewritten"
        assert (
            cause.detail
            == diagnose(
                RequestKeyFingerprint(messages=digest_messages(prev_messages)),
                RequestKeyFingerprint(messages=digest_messages(cur_messages)),
            ).detail
        )
        # Only msg[2] of each list was digested.
        assert 0 < digested <= 2 * (len(cur_messages[2]["content"]) + 1)

    @pytest.mark.parametrize(("before", "after"), [(1, True), (1, 1.0), (0, False), (0.0, -0.0)])
    def test_raw_messages_see_a_type_only_change(self, before, after):
        """``1 == True`` in Python, but the provider's cache key sees ``1`` and ``true``."""

        def history(value):
            messages = _body()["messages"]
            messages[1]["content"].append(
                {"type": "tool_use", "id": "t1", "name": "Set", "input": {"enabled": value}}
            )
            return messages

        prev, cur = history(before), history(after)
        cause = diagnose(None, None, previous_messages=prev, current_messages=cur)
        assert cause.cause == "message_rewritten"
        assert (
            cause.detail
            == diagnose(
                RequestKeyFingerprint(messages=digest_messages(prev)),
                RequestKeyFingerprint(messages=digest_messages(cur)),
            ).detail
        )

    def test_unkeyed_previous_skips_non_message_segments(self):
        # A tracker restored without a fingerprint cannot blame the tools.
        prev = RequestKeyFingerprint(messages=digest_messages(_body()["messages"]))
        cur = _fp(_body(model="claude-opus-4-1"))
        assert diagnose(prev, cur).cause == "unknown"

    def test_rewrite_tokens_carried_and_priced(self, monkeypatch: pytest.MonkeyPatch):
        import headroom.cache.miss_forensics as mf

        monkeypatch.setattr(mf, "price_cache_write", lambda model, tokens, ttl: 1.5)
        cause = diagnose(_fp(_body()), _fp(_body()), rewrite_tokens=120_000, model="m")
        assert cause.rewrite_tokens == 120_000
        assert cause.rewrite_usd == 1.5
        unpriced = diagnose(_fp(_body()), _fp(_body()), rewrite_tokens=120_000)
        assert unpriced.rewrite_usd == 0.0

    def test_rewrite_priced_per_ttl_when_usage_splits_it(self, monkeypatch: pytest.MonkeyPatch):
        import headroom.pricing.litellm_pricing as lp

        monkeypatch.setattr(lp, "get_model_pricing", lambda model: None)
        # claude-3-haiku-20240307: $0.25/1M input; 5m write 1.25x, 1h write 2x.
        # System and tools marked 1h, messages 5m: max_ttl is 1h.
        cur = _body()
        cur["system"][1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
        kwargs = {"rewrite_tokens": 1_000_000, "model": "claude-3-haiku-20240307"}
        unsplit = diagnose(_fp(_body()), _fp(cur), **kwargs)
        assert unsplit.rewrite_usd == 0.5  # every token at the 1h rate
        split = diagnose(
            _fp(_body()),
            _fp(cur),
            rewrite_5m_tokens=800_000,
            rewrite_1h_tokens=200_000,
            **kwargs,
        )
        assert split.rewrite_tokens == 1_000_000
        assert split.rewrite_usd == round(0.8 * 0.3125 + 0.2 * 0.5, 6)


class TestPricing:
    def test_unpriced_model_is_zero(self):
        assert price_cache_write("no-such-model-xyz", 10_000) == 0.0
        assert price_cache_write("claude-sonnet-4-5", 0) == 0.0
        assert price_cache_write("", 10_000) == 0.0

    def test_anthropic_catalog_fallback(self, monkeypatch: pytest.MonkeyPatch):
        import headroom.pricing.litellm_pricing as lp

        monkeypatch.setattr(lp, "get_model_pricing", lambda model: None)
        # claude-3-haiku-20240307: $0.25/1M input -> 5m write 1.25x, 1h write 2x.
        assert price_cache_write("claude-3-haiku-20240307", 1_000_000) == 0.3125
        assert price_cache_write("claude-3-haiku-20240307", 1_000_000, "1h") == 0.5


class TestTrackerIntegration:
    """A tools-only or system-only change is a prefix change, not unknown."""

    def _warm(self, tracker: PrefixCacheTracker, body: dict) -> None:
        tracker.update_from_response(
            cache_read_tokens=500,
            cache_write_tokens=500,
            messages=body["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(body),
        )

    def test_tools_only_change_is_attributed(self):
        tracker = PrefixCacheTracker("anthropic")
        self._warm(tracker, _body())
        cur = _body()
        cur["tools"].append(_tool("Bash"))
        miss = tracker.classify_cache_miss(
            0,
            cur["messages"],
            idle_seconds=10,
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
            cache_write_tokens=50_000,
        )
        assert miss.is_miss is True
        assert miss.reason == MISS_PREFIX_CHANGE
        assert miss.prefix_changed is True
        assert miss.cause == "tools_added"
        assert miss.cause_detail == "tool:Bash"
        assert miss.rewrite_tokens == 50_000
        described = miss.describe()
        assert "reason=prefix_change" in described
        assert "cause=tools_added" in described
        assert "detail=tool:Bash" in described
        assert "rewrite_tokens=50,000" in described

    def test_system_only_change_is_attributed(self):
        tracker = PrefixCacheTracker("anthropic")
        self._warm(tracker, _body())
        cur = _body()
        cur["system"][0]["text"] = "You are a terse assistant."
        miss = tracker.classify_cache_miss(
            0,
            cur["messages"],
            idle_seconds=10,
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
        )
        assert miss.reason == MISS_PREFIX_CHANGE
        assert miss.cause == "system_changed"
        assert miss.cause_detail == "system[0]"

    def test_stable_key_stays_unknown(self):
        tracker = PrefixCacheTracker("anthropic")
        self._warm(tracker, _body())
        miss = tracker.classify_cache_miss(
            0,
            _body()["messages"],
            idle_seconds=10,
            key_fingerprint=RequestKeyFingerprint.from_request(_body()),
        )
        assert miss.reason == MISS_UNKNOWN
        assert miss.cause == "unknown"
        assert miss.cause_detail is None

    def test_moved_marker_only_is_unknown_with_detail(self):
        tracker = PrefixCacheTracker("anthropic")
        self._warm(tracker, _body())
        cur = _body()
        del cur["messages"][2]["content"][1]["cache_control"]
        miss = tracker.classify_cache_miss(
            0,
            cur["messages"],
            idle_seconds=10,
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
        )
        # The raw compare still flags the moved marker (unchanged behaviour);
        # the diagnosis says that no content it can see changed.
        assert miss.cause == "unknown"
        assert miss.cause_detail == "messages:no_visible_content_change"

    def test_ttl_expiry_still_wins_and_carries_cause(self):
        tracker = PrefixCacheTracker("anthropic")
        self._warm(tracker, _body())
        miss = tracker.classify_cache_miss(
            0,
            _body()["messages"],
            idle_seconds=400,
            key_fingerprint=RequestKeyFingerprint.from_request(_body(model="claude-opus-4-1")),
        )
        assert miss.reason == "ttl_expiry"
        assert miss.cause == "model_changed"

    def test_diagnosis_failure_falls_back_to_unknown(self, monkeypatch: pytest.MonkeyPatch):
        import headroom.cache.miss_forensics as mf

        def boom(*args, **kwargs):
            raise ValueError("diagnosis bug")

        monkeypatch.setattr(mf, "diagnose", boom)
        tracker = PrefixCacheTracker("anthropic")
        self._warm(tracker, _body())
        cur = _body()
        cur["tools"].append(_tool("Bash"))
        miss = tracker.classify_cache_miss(
            0,
            cur["messages"],
            idle_seconds=10,
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
            cache_write_tokens=700,
        )
        # The turn is still classified and accounted, just without a cause.
        assert miss.is_miss is True
        assert miss.reason == MISS_UNKNOWN
        assert miss.cause == "unknown"
        assert miss.rewrite_tokens == 700

    def test_without_fingerprint_behaves_as_before(self):
        tracker = PrefixCacheTracker("anthropic")
        tracker.update_from_response(
            cache_read_tokens=500, cache_write_tokens=500, messages=_body()["messages"]
        )
        cur = _body()["messages"]
        cur[0]["content"] = "changed"
        miss = tracker.classify_cache_miss(0, cur, idle_seconds=10)
        assert miss.reason == MISS_PREFIX_CHANGE
        assert miss.cause == "message_rewritten"
        assert miss.cause_detail == "msg[0]/user:block[0].text"
        assert miss.rewrite_tokens == 0
        assert miss.rewrite_usd == 0.0


class TestLineageSplit:
    """The store starts a new lineage when the non-message cache key changes.

    That fresh tracker has no turn of its own, so before this change the
    provider miss it is about to see was reported as a silent cold start.
    """

    @staticmethod
    def _affinity(body: dict) -> str:
        # Same shape as the Anthropic handler's cache_affinity.
        return segment_fingerprint(
            {
                "model": body["model"],
                "tools": cache_key_tools(body.get("tools")),
                "tool_choice": None,
                "thinking": body.get("thinking"),
                "output_config": None,
            }
        )

    def _resolve(self, store: SessionTrackerStore, body: dict) -> PrefixCacheTracker:
        return contextvars.Context().run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=body["messages"],
            cache_affinity=self._affinity(body),
        )

    def _turn(self, store: SessionTrackerStore, body: dict, *, cached: int) -> PrefixCacheTracker:
        ctx = contextvars.Context()
        tracker = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=body["messages"],
            cache_affinity=self._affinity(body),
        )
        ctx.run(
            tracker.update_from_response,
            cache_read_tokens=0,
            cache_write_tokens=cached,
            messages=body["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(body),
        )
        return tracker

    def test_tools_change_splits_lineage_but_miss_is_still_attributed(self):
        store = SessionTrackerStore()
        first = self._turn(store, _body(), cached=3200)

        cur = _body()
        cur["messages"].append({"role": "assistant", "content": "ok"})
        cur["messages"].append({"role": "user", "content": "more"})
        cur["tools"].append(_tool("Bash"))
        ctx = contextvars.Context()
        tracker = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=cur["messages"],
            cache_affinity=self._affinity(cur),
        )
        assert tracker is not first  # a new lineage, as before

        miss = ctx.run(
            tracker.classify_cache_miss,
            0,
            cur["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
            cache_write_tokens=3300,
        )
        assert miss.is_miss is True
        assert miss.reason == MISS_PREFIX_CHANGE
        assert miss.expected_cached_tokens == 3200
        assert miss.cause == "tools_added"
        assert miss.cause_detail == "tool:Bash"
        assert miss.rewrite_tokens == 3300

        # Once the new lineage has a turn of its own, it stands on that.
        ctx.run(
            tracker.update_from_response,
            cache_read_tokens=0,
            cache_write_tokens=3300,
            messages=cur["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
        )
        assert tracker._split_predecessor is None

    def _split(self, store: SessionTrackerStore, *, cached: int = 3200):
        """(context, tracker, body) of a request that split off for a new tool."""
        self._turn(store, _body(), cached=cached)
        cur = _body()
        cur["messages"].append({"role": "assistant", "content": "ok"})
        cur["messages"].append({"role": "user", "content": "more"})
        cur["tools"].append(_tool("Bash"))
        ctx = contextvars.Context()
        tracker = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=cur["messages"],
            cache_affinity=self._affinity(cur),
        )
        assert tracker._split_predecessor is not None
        return ctx, tracker, cur

    @pytest.mark.parametrize("split", [True, False])
    def test_ttl_learner_gets_no_row_for_a_changed_key(self, split, monkeypatch, tmp_path):
        """The key changed, so a long idle gap does not bound the TTL."""
        from headroom.cache.ttl_observations import record_cache_observation

        path = tmp_path / "obs.jsonl"
        monkeypatch.setenv("HEADROOM_CACHE_TTL_LEARN", "1")
        monkeypatch.setenv("HEADROOM_CACHE_TTL_OBS_PATH", str(path))
        monkeypatch.delenv("HEADROOM_STATELESS", raising=False)
        store = SessionTrackerStore()
        if split:
            _, tracker, cur = self._split(store)
        else:
            cur = _body()
            tracker = self._turn(store, cur, cached=3200)
        miss = tracker.classify_cache_miss(
            0,
            cur["messages"],
            idle_seconds=5000,
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
        )
        assert miss.is_miss and miss.ttl_exceeded
        record_cache_observation(provider="anthropic", model="m", attribution=miss)
        assert path.exists() is not split

    def test_a_full_family_is_not_searched_for_a_predecessor(self, monkeypatch):
        import headroom.cache.prefix_tracker as pt

        store = SessionTrackerStore()
        self._turn(store, _body(), cached=3200)
        monkeypatch.setattr(store._default_config, "max_lineages_per_session", 1)
        searched = []
        monkeypatch.setattr(pt, "_appends_reply", lambda *a: searched.append(a) or True)
        cur = _body()
        cur["messages"] += [{"role": "assistant", "content": "ok"}]
        cur["tools"].append(_tool("Bash"))
        assert self._resolve(store, cur) is store._trackers["sid\x00overflow"]
        assert searched == []

    def test_a_response_with_no_snapshot_still_moves_the_key(self):
        """Its key change must not be blamed for the next miss too."""
        store = SessionTrackerStore()
        body = _body()
        tracker = self._turn(store, body, cached=3200)
        faster = RequestKeyFingerprint.from_request(_body(speed="fast"))

        def miss():
            return tracker.classify_cache_miss(0, body["messages"], key_fingerprint=faster)

        assert miss().cause == "speed_changed"
        tracker.note_unrecorded_key(faster)
        assert miss().cause == "unknown"

        ctx, tracker, cur = self._split(SessionTrackerStore())
        key = RequestKeyFingerprint.from_request(cur)
        args = (tracker.classify_cache_miss, 0, cur["messages"])
        assert ctx.run(*args, key_fingerprint=key).cause == "tools_added"
        ctx.run(tracker.note_unrecorded_key, key)
        assert ctx.run(*args, key_fingerprint=key).is_miss is False

    def test_split_predecessor_counts_once_toward_the_budget(self):
        """Its messages are the predecessor's own until that tracker goes."""
        store = SessionTrackerStore()
        big = {"role": "user", "content": "x" * 400_000}
        old = _body(messages=[big])
        self._turn(store, old, cached=3200)
        alone = store._tracked_bytes()
        cur = _body(messages=[big, {"role": "assistant", "content": "ok"}], tools=[_tool("Bash")])
        tracker = self._resolve(store, cur)
        assert tracker._split_predecessor is not None
        key = next(k for k, t in store._trackers.items() if t is tracker)
        # The new lineage's own snapshot of the history, and nothing twice.
        both = store._tracked_bytes()
        assert both - alone < 450_000
        freed = store._release("sid")
        store._discard_tracker("sid")
        left = store._tracked_bytes()
        assert left == both - freed
        assert left > 800_000  # its snapshot, and the predecessor's messages
        tracker._split_predecessor = None
        assert left - store._tracked_bytes() > 400_000
        assert store._tracked_bytes() == store._held_bytes(key)

    def test_measuring_pending_splits_is_linear_in_trackers(self, monkeypatch):
        """Failed requests leave splits pending; each must not cost every tracker."""
        import headroom.cache.prefix_tracker as pt

        lookups = 0

        class CountedId(int):
            """An object id that counts the set and dict lookups made with it."""

            def __hash__(self) -> int:
                nonlocal lookups
                lookups += 1
                return int.__hash__(self)

        monkeypatch.setattr(pt, "id", lambda obj: CountedId(id(obj)), raising=False)

        def cost(pending: int) -> int:
            nonlocal lookups
            store = SessionTrackerStore()
            for i in range(pending):
                tracker = store.get_or_create(f"s{i}", "anthropic")
                tracker._split_predecessor = (1, [{"role": "user", "content": "x"}], None, 0.0)
            store._tracked_bytes()  # sizes are cached from here on
            lookups = 0
            store._tracked_bytes()
            return lookups

        small, large = cost(50), cost(200)
        assert 0 < large < 5 * small  # four times the trackers

    def test_tools_change_after_a_progress_summary_is_attributed(self):
        """A completed fork (progress summary) does not hide the main turn's cache.

        Claude Code's progress summary resends the history with a prompt added
        to the last user message and becomes the lineage's latest snapshot.
        The next main turn extends the turn before it; when its tools changed,
        the miss is diagnosed against that main turn, not the summary.
        """
        store = SessionTrackerStore()
        main = _body()
        first = self._turn(store, main, cached=3200)

        summary = copy.deepcopy(main)
        summary["messages"][-1]["content"].append(
            {"type": "text", "text": "Summarize your progress so far."}
        )
        assert self._turn(store, summary, cached=3350) is first

        cur = copy.deepcopy(main)
        cur["messages"].append({"role": "assistant", "content": "ok"})
        cur["messages"].append({"role": "user", "content": "more"})
        cur["tools"].append(_tool("Bash"))
        ctx = contextvars.Context()
        tracker = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=cur["messages"],
            cache_affinity=self._affinity(cur),
        )
        assert tracker is not first

        miss = ctx.run(
            tracker.classify_cache_miss,
            0,
            cur["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
            cache_write_tokens=3300,
        )
        assert miss.is_miss is True
        assert miss.reason == MISS_PREFIX_CHANGE
        # The main turn's cached prefix, not the summary's.
        assert miss.expected_cached_tokens == 3200
        assert miss.cause == "tools_added"
        assert miss.cause_detail == "tool:Bash"

    def test_system_change_under_one_session_id_is_attributed(self):
        # The Anthropic handler resolves lineages on the system prompt as a
        # leading role:"system" entry followed by the messages, so a changed
        # system prompt under one x-headroom-session-id starts a new lineage.
        store = SessionTrackerStore()

        def session_messages(body: dict) -> list[dict]:
            system = [{k: v for k, v in b.items() if k != "cache_control"} for b in body["system"]]
            return [{"role": "system", "content": system}, *body["messages"]]

        first_body = _body()
        first_body["system"][0]["text"] = "Today is 2026-11-08T10:00:00Z. Be careful."
        ctx = contextvars.Context()
        first = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=session_messages(first_body),
            cache_affinity=self._affinity(first_body),
        )
        ctx.run(
            first.update_from_response,
            cache_read_tokens=0,
            cache_write_tokens=3200,
            messages=first_body["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(first_body),
        )

        cur = _body()
        cur["system"][0]["text"] = "Today is 2026-11-08T10:05:00Z. Be careful."
        cur["messages"].append({"role": "assistant", "content": "ok"})
        cur["messages"].append({"role": "user", "content": "more"})
        ctx = contextvars.Context()
        tracker = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=session_messages(cur),
            cache_affinity=self._affinity(cur),
        )
        assert tracker is not first  # separate lineages, as before
        miss = ctx.run(
            tracker.classify_cache_miss,
            0,
            cur["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
        )
        assert miss.is_miss is True
        assert miss.expected_cached_tokens == 3200
        assert miss.cause == "system_volatile"
        assert miss.cause_detail == "system[0]"

    @staticmethod
    def _session_turn(
        store: SessionTrackerStore, system: str, messages: list[dict], *, cached: int | None
    ) -> tuple[PrefixCacheTracker, object]:
        """Resolve one request as the Anthropic handler does: the system
        prompt leads the lineage chain as a role:"system" entry. With
        ``cached`` the turn is answered; otherwise its miss is classified."""
        body = _body(system=[{"type": "text", "text": system}], messages=messages)
        chain = [{"role": "system", "content": body["system"]}, *messages]
        affinity = TestLineageSplit._affinity(body)
        fp = RequestKeyFingerprint.from_request(body)
        ctx = contextvars.Context()
        tracker = ctx.run(
            store.resolve_tracker, "sid", "anthropic", messages=chain, cache_affinity=affinity
        )
        if cached is None:
            return tracker, ctx.run(tracker.classify_cache_miss, 0, messages, key_fingerprint=fp)
        ctx.run(
            tracker.update_from_response,
            cache_read_tokens=0,
            cache_write_tokens=cached,
            messages=messages,
            key_fingerprint=fp,
        )
        return tracker, None

    def test_fan_out_worker_with_its_own_system_is_not_linked(self):
        # Two workers under one session header, each with its own system
        # prompt and the same opening. Worker B never had a cached prefix.
        store = SessionTrackerStore()
        go = [{"role": "user", "content": "Go."}]
        a, _ = self._session_turn(store, "You are worker A.", go, cached=3200)
        b, miss = self._session_turn(store, "You are worker B.", list(go), cached=None)
        assert b is not a
        assert b._split_predecessor is None
        assert miss.is_miss is False
        assert miss.reason == MISS_COLD_START

    def test_side_query_with_its_own_system_is_not_linked(self):
        # A title / summary call over the main conversation's history with a
        # different system prompt: first on turn 1 (same messages), then on
        # a later turn with an extra user instruction but no new reply.
        store = SessionTrackerStore()
        u1 = [{"role": "user", "content": "Fix the bug."}]
        self._session_turn(store, "You are Claude Code.", u1, cached=3200)
        side, miss = self._session_turn(store, "Write a title.", list(u1), cached=None)
        assert side._split_predecessor is None
        assert miss.is_miss is False

        turn2 = [*u1, {"role": "assistant", "content": "On it."}, {"role": "user", "content": "go"}]
        self._session_turn(store, "You are Claude Code.", turn2, cached=3400)
        summary = [*turn2, {"role": "user", "content": "Summarize the above."}]
        side, miss = self._session_turn(store, "Summarize.", summary, cached=None)
        assert side._split_predecessor is None
        assert miss.is_miss is False
        assert miss.reason == MISS_COLD_START

    @pytest.mark.parametrize("turns_before", [1, 2])
    def test_real_system_change_mid_conversation_is_still_attributed(self, turns_before):
        store = SessionTrackerStore()
        history = [{"role": "user", "content": "Fix the bug."}]
        first = None
        for n in range(turns_before):
            if n:
                history = [
                    *history,
                    {"role": "assistant", "content": f"step {n}"},
                    {"role": "user", "content": f"next {n}"},
                ]
            first, _ = self._session_turn(store, "You are Claude Code.", history, cached=3200)
        cur = [
            *history,
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "more"},
        ]
        tracker, miss = self._session_turn(
            store, "You are Claude Code. Never use Bash.", cur, cached=None
        )
        assert tracker is not first
        assert miss.is_miss is True
        assert miss.reason == MISS_PREFIX_CHANGE
        assert miss.expected_cached_tokens == 3200
        assert miss.cause == "system_changed"
        assert miss.cause_detail == "system[0]"

    def test_sibling_is_diagnosed_against_the_turn_it_resumed(self):
        # Two siblings fork off turn 1. Sibling A (1h TTL) answers first; B
        # (5m, like turn 1) must be compared with turn 1, not with A, or its
        # miss reads as a TTL downgrade it never made.
        store = SessionTrackerStore()
        self._turn(store, _body(), cached=3200)

        def sibling(text: str, ttl: str | None) -> dict:
            body = _body()
            if ttl:
                body["system"][1]["cache_control"] = {"type": "ephemeral", "ttl": ttl}
            body["messages"].append({"role": "assistant", "content": "ok"})
            body["messages"].append({"role": "user", "content": text})
            return body

        a_body, b_body = sibling("a", "1h"), sibling("b", None)
        a_ctx, b_ctx = contextvars.Context(), contextvars.Context()
        a = a_ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=a_body["messages"],
            cache_affinity=self._affinity(a_body),
        )
        b = b_ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=b_body["messages"],
            cache_affinity=self._affinity(b_body),
        )
        assert a is b
        a_ctx.run(
            a.update_from_response,
            cache_read_tokens=3200,
            cache_write_tokens=100,
            messages=a_body["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(a_body),
        )
        assert a._last_key_fingerprint.max_ttl() == "1h"

        miss = b_ctx.run(
            b.classify_cache_miss,
            0,
            b_body["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(b_body),
        )
        assert miss.is_miss is True
        assert miss.cause == "unknown"

        # A later turn resuming turn A gets A's fingerprint back.
        later = sibling("a", "1h")
        later["messages"].append({"role": "assistant", "content": "done"})
        later["messages"].append({"role": "user", "content": "again"})
        ctx = contextvars.Context()
        resumed = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=later["messages"],
            cache_affinity=self._affinity(later),
        )
        assert ctx.run(resumed._request_key_fingerprint).max_ttl() == "1h"

    def test_split_lineage_that_reads_cache_is_a_hit_not_a_miss(self):
        store = SessionTrackerStore()
        self._turn(store, _body(), cached=3200)
        cur = _body(model="claude-opus-4-1")
        ctx = contextvars.Context()
        tracker = ctx.run(
            store.resolve_tracker,
            "sid",
            "anthropic",
            messages=cur["messages"],
            cache_affinity=self._affinity(cur),
        )
        result = ctx.run(tracker.classify_cache_miss, 900, cur["messages"])
        assert result.is_miss is False
        assert result.reason == MISS_COLD_START

    def test_unrelated_conversation_is_still_a_cold_start(self):
        store = SessionTrackerStore()
        self._turn(store, _body(), cached=3200)
        other = _body(model="claude-opus-4-1")
        other["messages"] = [{"role": "user", "content": "something else entirely"}]
        tracker = self._resolve(store, other)
        result = tracker.classify_cache_miss(0, other["messages"])
        assert result.is_miss is False
        assert result.reason == MISS_COLD_START
        assert tracker._split_predecessor is None


class TestRepeatedSegmentsAreNotRehashed:
    """The fingerprint is taken on every response, hits included."""

    def test_equal_system_and_tools_reuse_digests(self, monkeypatch: pytest.MonkeyPatch):
        import headroom.cache.miss_forensics as mf

        first = RequestKeyFingerprint.from_request(_body())
        calls = {"stabilize": 0, "tools": 0}
        real_stabilize, real_tools = mf.stabilize_volatile_text, mf._digest_tools_uncached

        def stabilize(text):
            calls["stabilize"] += 1
            return real_stabilize(text)

        def tools(value):
            calls["tools"] += 1
            return real_tools(value)

        monkeypatch.setattr(mf, "stabilize_volatile_text", stabilize)
        monkeypatch.setattr(mf, "_digest_tools_uncached", tools)
        # A new request carries equal but freshly parsed objects.
        again = RequestKeyFingerprint.from_request(json.loads(json.dumps(_body())))
        assert calls == {"stabilize": 0, "tools": 0}
        assert again == first
        assert again.tools is first.tools

    def test_a_changed_tool_or_system_block_is_digested_again(self):
        first = RequestKeyFingerprint.from_request(_body())
        cur = _body()
        cur["tools"][0]["description"] = "Read files, now with globs"
        cur["system"][0]["text"] = "You are a careful assistant at 2026-12-21T10:00:00Z."
        changed = RequestKeyFingerprint.from_request(cur)
        assert changed.tools[0].digest != first.tools[0].digest
        assert changed.system[0].digest != first.system[0].digest
        assert diagnose(first, changed).cause == "tool_schema_changed"

    def test_two_lists_under_the_same_names_both_stay_memoised(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import headroom.cache.miss_forensics as mf

        # Claude Code in two repos: same tool names, different descriptions.
        repo_a, repo_b = _body()["tools"], _body()["tools"]
        repo_b[0]["description"] = "Read files in repo B"
        mf.digest_tools(repo_a), mf.digest_tools(repo_b)
        calls = []
        real = mf._digest_tools_uncached
        monkeypatch.setattr(mf, "_digest_tools_uncached", lambda t: calls.append(1) or real(t))
        for _ in range(3):
            assert mf.digest_tools(json.loads(json.dumps(repo_a))) == real(repo_a)
            assert mf.digest_tools(json.loads(json.dumps(repo_b))) == real(repo_b)
        assert calls == []

    @pytest.mark.parametrize(("base", "minimum"), [(1, True), (1, 1.0), (0.0, -0.0)])
    def test_a_type_only_schema_change_is_digested_again(self, base, minimum):
        import headroom.cache.miss_forensics as mf

        def body(value):
            b = _body()
            b["tools"][0]["input_schema"]["properties"] = {"n": {"minimum": value}}
            return b

        first = RequestKeyFingerprint.from_request(body(base))
        changed = RequestKeyFingerprint.from_request(body(minimum))
        assert changed.tools == mf._digest_tools_uncached(body(minimum)["tools"])
        assert diagnose(first, changed).cause == "tool_schema_changed"

    def test_tools_memo_is_capped_by_size(self, monkeypatch: pytest.MonkeyPatch):
        import headroom.cache.miss_forensics as mf

        def tools(name: str, text: str) -> list[dict]:
            return [{**_tool(name), "description": text * 10_000}]

        def held() -> int:
            return sum(len(repr(v[0])) for entry in mf._TOOLS_MEMO.values() for v in entry)

        mf._TOOLS_MEMO.clear()
        monkeypatch.setattr(mf, "_TOOLS_MEMO_CHARS", 25_000)
        for name, text in (("A", "a"), ("A", "b"), ("B", "c"), ("A", "d")):
            assert mf.digest_tools(tools(name, text)) == mf._digest_tools_uncached(
                tools(name, text)
            )
            assert 0 < held() <= 25_000
        # The newest list stays, and one over the cap is never kept.
        kept = mf.digest_tools(tools("A", "d"))
        assert mf.digest_tools(tools("A", "d")) is kept
        before = held()
        mf.digest_tools(tools("C", "long"))
        assert held() == before

    def test_nothing_is_memoised_when_state_is_none(self, monkeypatch: pytest.MonkeyPatch):
        """HEADROOM_STATE=none keeps no system or tool text past the request."""
        import headroom.cache.miss_forensics as mf

        canary = "memo canary 7f3a91"
        body = _body()
        body["system"][0]["text"] = f"Workspace rules {canary}"
        body["tools"][0]["description"] = f"Read files {canary}"
        monkeypatch.setenv("HEADROOM_STATE", "none")
        first = RequestKeyFingerprint.from_request(copy.deepcopy(body))
        again = RequestKeyFingerprint.from_request(copy.deepcopy(body))
        assert canary not in repr(list(mf._SYSTEM_MEMO)) + repr(list(mf._TOOLS_MEMO.values()))
        monkeypatch.delenv("HEADROOM_STATE")
        assert first == again == RequestKeyFingerprint.from_request(copy.deepcopy(body))


class TestFingerprintMemory:
    def test_equal_fingerprints_are_kept_once(self):
        store = SessionTrackerStore()
        body = _body()
        history = body["messages"]
        fingerprints = []
        for turn in range(3):
            ctx = contextvars.Context()
            tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=history)
            ctx.run(
                tracker.update_from_response,
                cache_read_tokens=0,
                cache_write_tokens=3200,
                messages=history,
                key_fingerprint=RequestKeyFingerprint.from_request(json.loads(json.dumps(body))),
            )
            fingerprints.append(tracker._last_key_fingerprint)
            history = history + [
                {"role": "assistant", "content": f"a{turn}"},
                {"role": "user", "content": f"u{turn}"},
            ]
        assert fingerprints[0] is fingerprints[1] is fingerprints[2]
        kept = {id(fp) for fp in tracker._turn_fingerprints.values() if fp is not None}
        assert kept == {id(fingerprints[0])}

    def test_fingerprints_count_toward_the_byte_budget(self):
        store = SessionTrackerStore()
        ctx = contextvars.Context()
        tracker = ctx.run(store.resolve_tracker, "sid", "anthropic", messages=_body()["messages"])
        ctx.run(
            tracker.update_from_response,
            cache_read_tokens=0,
            cache_write_tokens=3200,
            messages=_body()["messages"],
        )
        without = store._tracked_bytes()
        tracker._last_key_fingerprint = RequestKeyFingerprint.from_request(_body())
        assert store._tracked_bytes() > without

    @pytest.mark.parametrize("shape", ["tools", "system", "messages"])
    def test_byte_estimate_matches_the_object_graph(self, shape):
        import sys

        from headroom.cache.prefix_tracker import _fingerprints_bytes

        def deep(obj, seen):
            if id(obj) in seen:
                return 0
            seen.add(id(obj))
            size = sys.getsizeof(obj)
            if isinstance(obj, (tuple, list)):
                size += sum(deep(x, seen) for x in obj)
            elif hasattr(obj, "__dict__"):
                size += sum(deep(v, seen) for v in vars(obj).values())
            elif hasattr(type(obj), "__slots__") and not isinstance(obj, str):
                size += sum(deep(getattr(obj, a), seen) for a in type(obj).__slots__)
            return size

        body = {"model": "claude-opus-5-5"}
        if shape == "tools":
            body["tools"] = [_tool(f"mcp__s__tool_{i}") for i in range(80)]
        elif shape == "system":
            body["system"] = [{"type": "text", "text": f"block {i}"} for i in range(4)]
        else:
            body["messages"] = [
                {"role": "user", "content": [{"type": "text", "text": f"m{i}"}] * (1 + i % 4)}
                for i in range(60)
            ]
        fp = RequestKeyFingerprint.from_request(body, include_messages=True)
        measured = deep(fp, set())
        assert abs(_fingerprints_bytes([fp]) - measured) <= measured // 10

    @staticmethod
    def _catalogue_store(groups):
        """A store with one tracker per (key, catalogue name) in ``groups``,
        each given the fingerprint of a fresh copy of that catalogue."""
        from headroom.cache.prefix_tracker import _fingerprints_bytes

        catalogues = {
            name: [
                {**_tool(f"{name}_{i}"), "description": f"{name} " + "d" * 200} for i in range(80)
            ]
            for name in {name for _, name in groups}
        }
        store = SessionTrackerStore()
        for n, (key, _) in enumerate(groups):
            store.get_or_create(key, "anthropic")._last_activity = time.time() - 100 + n
        empty = store._tracked_bytes()
        fps = []
        for key, name in groups:
            body = {"model": "m", "system": "sys", "tools": copy.deepcopy(catalogues[name])}
            fp = RequestKeyFingerprint.from_request(json.loads(json.dumps(body)))
            store._trackers[key]._last_key_fingerprint = fp
            fps.append(fp)
        return store, empty, _fingerprints_bytes(fps)

    def test_shared_tool_catalogue_is_counted_once(self):
        store, empty, held = self._catalogue_store([(f"s{i}", "a") for i in range(64)])
        charged = store._tracked_bytes() - empty
        assert held <= charged <= held + 64 * 256
        store._max_bytes = empty + held + 64 * 256
        store.get_or_create("s0", "anthropic")
        assert len(store._trackers) == 64

    def test_two_catalogues_are_each_counted_once(self):
        groups = [(f"a{i}", "a") for i in range(8)] + [(f"b{i}", "b") for i in range(8)]
        store, empty, held = self._catalogue_store(groups)
        charged = store._tracked_bytes() - empty
        assert held <= charged <= held + 16 * 256
        tools = {id(t._last_key_fingerprint.tools) for t in store._trackers.values()}
        assert len(tools) == 2

    @staticmethod
    def _oversized_store(private_kib: dict[str, int], sharing: tuple[str, ...]):
        """A store with a 1 MiB budget, trackers of about ``private_kib`` each
        (least recently used first) and one catalogue held by ``sharing``."""
        tools = [_tool(f"shared_{i}") for i in range(180)]
        store = SessionTrackerStore()
        for n, (key, kib) in enumerate(private_kib.items()):
            tracker = store.get_or_create(key, "anthropic")
            tracker._last_activity = time.time() - 100 + n
            tracker._last_original_messages = [{"role": "user", "content": "x" * (kib * 1024)}]
            if key in sharing:
                tracker._last_key_fingerprint = RequestKeyFingerprint.from_request(
                    {"model": "m", "tools": copy.deepcopy(tools)}
                )
        store._max_bytes = 1024 * 1024
        catalogue = _fingerprints_size(store._trackers[sharing[0]]._last_key_fingerprint.tools)
        assert 24 * 1024 < catalogue < 64 * 1024
        return store, catalogue

    def test_oversized_active_session_keeps_a_warm_one_sharing_its_catalogue(self):
        """The active tracker exceeds the budget only with the shared catalogue."""
        store, catalogue = self._oversized_store({"warm": 4, "active": 1008}, ("warm", "active"))
        private = store._held_bytes("active") if store._tracked_bytes() else 0
        assert private < store._max_bytes < private + catalogue
        for _ in range(2):  # the exemption must not skew the next measurement
            store.get_or_create("active", "anthropic")
            assert set(store._trackers) == {"warm", "active"}
        assert store._budget_evictions == 0

    def test_shared_catalogue_counts_for_the_sessions_beside_an_oversized_one(self):
        """Others fit on their own bytes, but not with the catalogue they hold."""
        store, catalogue = self._oversized_store(
            {"old": 505, "new": 505, "active": 1100}, ("old", "new", "active")
        )
        store._tracked_bytes()
        others = store._held_bytes("old") + store._held_bytes("new")
        assert others < store._max_bytes < others + catalogue
        store.get_or_create("active", "anthropic")
        assert set(store._trackers) == {"new", "active"}

    def test_catalogue_held_only_by_the_oversized_session_is_not_charged(self):
        store, _ = self._oversized_store({"warm": 1010, "active": 1008}, ("active",))
        store.get_or_create("active", "anthropic")
        assert set(store._trackers) == {"warm", "active"}

    def test_active_session_within_the_budget_still_counts(self):
        store, _ = self._oversized_store({"warm": 600, "active": 600}, ("warm", "active"))
        store.get_or_create("active", "anthropic")
        assert set(store._trackers) == {"active"}
        assert store._tracked_bytes() <= store._max_bytes

    def test_eviction_releases_a_catalogue_with_its_last_holder(self):
        groups = [(f"a{i}", "a") for i in range(3)] + [("b", "b")]
        store, _, _ = self._catalogue_store(groups)
        before = store._tracked_bytes()
        a_tools = store._trackers["a0"]._last_key_fingerprint.tools
        # Freeing one holder of a shared catalogue frees only its own bytes.
        store._max_bytes = before - 1
        store.get_or_create("b", "anthropic")
        assert "a0" not in store._trackers and "a1" in store._trackers
        assert before - store._tracked_bytes() < 1024
        # The catalogue's bytes go with its last holder, and the budget holds.
        store._max_bytes = store._tracked_bytes() - _fingerprints_size(a_tools) // 2
        store.get_or_create("b", "anthropic")
        assert set(store._trackers) == {"b"}
        after = store._tracked_bytes()
        assert after <= store._max_bytes
        assert before - after > _fingerprints_size(a_tools)


class TestModelIds:
    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-5-20261101",
            "anthropic/claude-opus-5-5",
            "bedrock/us.anthropic.claude-opus-5-5-v1:0",
            "us.anthropic.claude-opus-5-5-v1:0",
            "claude-opus-5-5@20261101",
            "claude-opus-5.5",
            "openrouter/anthropic/claude-opus-5.5",
            "claude-opus-5-5[1m]",
            "anthropic/claude-opus-5.5:beta",
            "openrouter/anthropic/claude-opus-5.5:thinking",
        ],
    )
    def test_decorated_ids_are_priced_like_the_plain_id(self, model):
        plain = price_cache_write("claude-opus-5-5", 1_000_000, "1h")
        assert plain > 0
        assert price_cache_write(model, 1_000_000, "1h") == plain
        assert default_effort(model) == "medium"

    def test_gateway_alias_is_priced_and_defaulted_as_its_target(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("HEADROOM_MODEL_ALIAS_MAP", '{"claude-opus": "claude-opus-5-5"}')
        assert price_cache_write("claude-opus", 1_000_000, "5m") == price_cache_write(
            "claude-opus-5-5", 1_000_000, "5m"
        )
        assert default_effort("claude-opus") == "medium"

    @pytest.mark.parametrize(
        ("model", "key"),
        [
            ("global.anthropic.claude-fable-5-2-v1:0", "claude-fable-5-2"),
            ("claude-sonnet-5-5-20261201", "claude-sonnet-5-5"),
            ("vertex_ai/claude-haiku-5-5@20261101", "claude-haiku-5-5"),
            ("Claude-Opus-5-55", "claude-opus-5-55"),
            ("gpt-5", "gpt-5"),
            ("anthropic/claude-opus-5.5:beta", "claude-opus-5-5"),
            ("bedrock/us.anthropic.claude-opus-5-5-v1:0", "claude-opus-5-5"),
        ],
    )
    def test_claude_model_key(self, model, key):
        assert claude_model_key(model) == key

    def test_effort_default_does_not_match_a_longer_version(self):
        assert default_effort("claude-opus-5-55") == "high"
        assert default_effort("claude-sonnet-5.5") == "high"


class TestCheckpointTtlLifetime:
    """TTL expiry is judged against the TTL the cached prefix was written with."""

    @staticmethod
    def _warm(tracker: PrefixCacheTracker, body: dict) -> None:
        tracker.update_from_response(
            cache_read_tokens=0,
            cache_write_tokens=5000,
            messages=body["messages"],
            key_fingerprint=RequestKeyFingerprint.from_request(body),
        )

    @staticmethod
    def _body_with_ttl(ttl: str | None) -> dict:
        body = _body()
        marker = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
        body["system"][1]["cache_control"] = marker
        del body["messages"][2]["content"][1]["cache_control"]
        return body

    def test_one_hour_breakpoint_idle_ten_minutes_is_not_expiry(self):
        tracker = PrefixCacheTracker("anthropic")
        body = self._body_with_ttl("1h")
        self._warm(tracker, body)
        miss = tracker.classify_cache_miss(
            0,
            body["messages"],
            idle_seconds=600,
            key_fingerprint=RequestKeyFingerprint.from_request(body),
        )
        assert miss.is_miss is True
        assert miss.ttl_exceeded is False
        assert miss.cache_ttl_seconds == 3600
        assert miss.reason == MISS_UNKNOWN

    def test_five_minute_write_then_one_hour_request_still_expired(self):
        tracker = PrefixCacheTracker("anthropic")
        self._warm(tracker, self._body_with_ttl(None))
        cur = self._body_with_ttl("1h")
        miss = tracker.classify_cache_miss(
            0,
            cur["messages"],
            idle_seconds=400,
            key_fingerprint=RequestKeyFingerprint.from_request(cur),
        )
        assert miss.ttl_exceeded is True
        assert miss.cache_ttl_seconds == 300


class TestImages:
    @staticmethod
    def _image() -> dict:
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
        }

    def test_image_added_in_the_tail(self):
        prev = _body()
        cur = _body()
        cur["messages"] += [
            {"role": "assistant", "content": "d"},
            {"role": "user", "content": [self._image()]},
        ]
        for cause in (
            _diagnose(prev, cur),
            diagnose(
                RequestKeyFingerprint.from_request(prev),
                RequestKeyFingerprint.from_request(cur),
                previous_messages=prev["messages"],
                current_messages=cur["messages"],
            ),
        ):
            assert (cause.cause, cause.segment) == ("images_added", "messages")
            assert cause.detail == "msg[4]/user:block[0].image"
            assert cause.prefix_changed is True

    def test_image_in_a_tool_result_removed(self):
        prev = _body()
        prev["messages"][2]["content"][0]["content"] = [
            {"type": "text", "text": "screenshot"},
            self._image(),
        ]
        cur = _body()
        cause = _diagnose(prev, cur)
        assert cause.cause == "images_removed"
        assert cause.detail == "msg[2]/user:block[0].image"

    def test_a_second_image_is_attributed(self):
        prev = _body()
        prev["messages"][2]["content"][0]["content"] = [self._image()]
        cur = json.loads(json.dumps(prev))
        cur["messages"] += [
            {"role": "assistant", "content": "d"},
            {"role": "user", "content": [self._image()]},
        ]
        cause = _diagnose(prev, cur)
        assert (cause.cause, cause.detail) == ("images_added", "msg[4]/user:block[0].image")

    def test_an_earlier_rewrite_is_named_before_an_appended_image(self):
        prev = _body()
        cur = _body()
        cur["messages"][0]["content"] = "rewritten"
        cur["messages"] += [
            {"role": "assistant", "content": "d"},
            {"role": "user", "content": [self._image()]},
        ]
        for cause in (
            _diagnose(prev, cur),
            diagnose(
                RequestKeyFingerprint.from_request(prev),
                RequestKeyFingerprint.from_request(cur),
                previous_messages=prev["messages"],
                current_messages=cur["messages"],
            ),
        ):
            assert cause.cause == "message_rewritten"
            assert cause.detail.startswith("msg[0]/")

    def test_images_on_both_sides_are_not_a_cause(self):
        prev = _body()
        prev["messages"][0] = {"role": "user", "content": [self._image()]}
        cur = json.loads(json.dumps(prev))
        cur["messages"].append({"role": "assistant", "content": "ok"})
        assert _diagnose(prev, cur).cause == "unknown"
