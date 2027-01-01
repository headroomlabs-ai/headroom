"""Information-preserving compaction for EXCLUDED tool output.

Excluded tools (Grep/Glob/Write/Edit) are protected from *lossy* compression for
accuracy. This feature still compacts them by detected shape, using only
reversible / data-preserving transforms:

* SEARCH (grep)  -> ripgrep --heading fold   [byte-lossless]
* LOG            -> run-collapse [byte-lossless, colour codes kept]
* JSON           -> whitespace-minify         [data-lossless; same object, NOT byte-exact]

Source code and glob path-lists match nothing -> untouched. Always on
(information-preserving, so it needs no feature gate) in every path.

File-READ tools (`Read`/`read`, Copilot's `view`) are the exception: they are in
DEFAULT_VERBATIM_EXCLUDE_TOOLS and skip the fold entirely, because their bytes
come back to us as the model's `Edit(old_string=...)` anchor and must therefore
be byte-faithful, not merely recoverable.
"""

from __future__ import annotations

import json

import pytest

from headroom.providers import OpenAIProvider
from headroom.tokenizer import Tokenizer
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
from headroom.transforms.lossless_compaction import expand_runs, search_unheading
from headroom.transforms.lossless_provider import (
    get_lossless_provider,
    set_lossless_provider,
)

GREP = "".join(
    f"src/module_{f}.py:{ln * 3}:matched occurrence with some real content here\n"
    for f in range(6)
    for ln in range(15)
)
LOG = "".join(
    f"\x1b[32m2026-07-03 INFO worker {i % 3} processing job batch\x1b[0m\n" for i in range(40)
)
LOG += "".join("2026-07-03 WARN transient retry, backing off\n" for _ in range(25))
JSON = json.dumps(
    {"users": [{"id": i, "name": f"user{i}", "active": i % 2 == 0} for i in range(40)]},
    indent=2,
)
CODE = "def foo(x):\n    return x + 1\n\nclass Bar:\n    value = 42\n" * 30
GLOB = "\n".join(f"src/module_{i}.py" for i in range(60)) + "\n"


@pytest.fixture
def tokenizer():
    provider = OpenAIProvider()
    return Tokenizer(provider.get_token_counter("gpt-4o"), "gpt-4o")


def _compact(content: str):
    router = ContentRouter(ContentRouterConfig())
    return router._lossless_compact_excluded(content)


# --- helper: right transform per shape, right guarantee ---


def test_grep_search_fold_is_byte_lossless():
    out, kind = _compact(GREP)
    assert kind == "search"
    assert len(out) < len(GREP)
    assert search_unheading(out) == GREP  # byte-exact


def test_log_compaction_is_byte_exact():
    out, kind = _compact(LOG)
    assert kind == "log"
    assert len(out) < len(LOG)
    assert expand_runs(out) == LOG  # colour codes included


def test_json_minify_is_data_lossless():
    out, kind = _compact(JSON)
    assert kind == "json"
    assert len(out) < len(JSON)
    assert json.loads(out) == json.loads(JSON)  # same object; NOT byte-exact


def test_source_and_glob_untouched():
    assert _compact(CODE) is None
    assert _compact(GLOB) is None


# --- end-to-end through the router pipeline (excluded tools) ---


def _run(content: str, tool: str, tokenizer):
    router = ContentRouter(ContentRouterConfig())
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "function": {"name": tool, "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": content},
    ]
    result = router.apply(messages, tokenizer, compress_user_messages=True)
    return result.messages[1]["content"], result.transforms_applied


def test_pipeline_folds_grep_and_recovers(tokenizer):
    out, transforms = _run(GREP, "grep", tokenizer)
    assert "router:excluded:lossless_search" in transforms
    assert search_unheading(out) == GREP


# The two shape tests below drive `grep`, not `read`. A file-read tool is now
# short-circuited before the fold ever runs (see the byte-faithfulness tests
# further down), so `read` would prove nothing about the fold. `grep` is
# excluded-but-foldable: its output is search results the agent greps again,
# never a string it re-emits as an Edit anchor.


def test_pipeline_compacts_log_from_excluded_tool(tokenizer):
    out, transforms = _run(LOG, "grep", tokenizer)
    assert "router:excluded:lossless_log" in transforms
    assert expand_runs(out) == LOG


def test_pipeline_minifies_json_from_excluded_tool(tokenizer):
    out, transforms = _run(JSON, "grep", tokenizer)
    assert "router:excluded:lossless_json" in transforms
    assert json.loads(out) == json.loads(JSON)  # data-lossless (same object)


def test_pipeline_leaves_source_read_untouched(tokenizer):
    out, _ = _run(CODE, "read", tokenizer)
    assert out == CODE


# --- file reads must be BYTE-faithful, not merely recoverable ----------------
#
# Regression for the read-then-Edit miss: `Read`/`read` were excluded from LOSSY
# compression but not from the excluded-tool lossless fold, so a read of a
# pretty-printed JSON file came back json-min'd. That fold is data-lossless and
# the proxy can invert it -- but the inverse runs on OUR side, while the copy
# that has to match on disk is typed by the MODEL from the bytes it was shown.
# It built `Edit(old_string=...)` out of minified JSON, the file on disk was
# still pretty-printed, the edit missed, and the retry turn cost more than the
# ~480 tokens the fold saved. Copilot's equivalent `view` was already protected;
# `Read` was the asymmetry.


def _run_anthropic(content: str, tool: str, tokenizer):
    """Claude Code's own wire shape: tool_use / tool_result content blocks.

    Gated by a *separate* guard from the OpenAI chat path (`_run`), so the
    byte-exact rule has to be asserted on both or one wire keeps folding.
    """
    router = ContentRouter(ContentRouterConfig())
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": tool, "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}],
        },
    ]
    result = router.apply(messages, tokenizer, compress_user_messages=True)
    return result.messages[1]["content"][0]["content"], result.transforms_applied


@pytest.mark.parametrize("shape", [_run, _run_anthropic], ids=["openai_chat", "anthropic_blocks"])
@pytest.mark.parametrize("tool", ["Read", "read", "view"])
@pytest.mark.parametrize("body", [JSON, LOG, GREP], ids=["json", "log", "grep"])
def test_file_read_result_is_byte_exact(shape, tool, body, tokenizer):
    out, transforms = shape(body, tool, tokenizer)
    assert out == body, f"{tool} result was rewritten; the model's Edit anchor would miss"
    assert "router:excluded:tool" in transforms
    assert not any(t.startswith("router:excluded:lossless") for t in transforms)


def test_read_json_edit_anchor_survives(tokenizer):
    """The exact failure this protects: an Edit anchor copied out of a Read.

    `old_string` is a verbatim slice of the pretty-printed file. Before the fix
    the model saw minified JSON, so the anchor it could construct was not a
    substring of the file on disk and `Edit` missed.
    """
    anchor = '  "users": [\n    {\n      "id": 0,'
    assert anchor in JSON  # the anchor is real on disk
    shown, _ = _run(JSON, "Read", tokenizer)
    assert anchor in shown


@pytest.mark.parametrize("tool", ["Read", "read_file", "Skill"])
def test_read_is_not_cross_turn_deduped(tool, tokenizer):
    """A byte-exact tool's repeat is forwarded whole, never as a dedup pointer.

    The pointer (``[↑NL same as msg M: 'anchor']``) names Headroom's message
    index, which the model is never shown, so a folded re-read is unreadable to
    it even though keep-earliest leaves the first copy in the window (#5064).
    """
    config = ContentRouterConfig()
    config.enable_cross_turn_dedup = True
    router = ContentRouter(config)
    messages = []
    for k in range(3):
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [{"id": f"c{k}", "function": {"name": tool, "arguments": "{}"}}],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"c{k}", "content": CODE})
    result = router.apply(messages, tokenizer, compress_user_messages=True)
    outs = [m["content"] for m in result.messages if m.get("role") == "tool"]
    assert outs == [CODE, CODE, CODE]


# --- pluggable lossless provider seam ---------------------------------------


@pytest.fixture(autouse=True)
def _reset_provider():
    """Never leak a registered provider between tests."""
    yield
    set_lossless_provider(None)


def test_default_no_provider_uses_builtin():
    # Unset (default) → built-in folds run; GREP compacts via search-heading.
    assert get_lossless_provider() is None
    out, kind = _compact(GREP)
    assert kind == "search" and search_unheading(out) == GREP


def test_registered_provider_is_authoritative():
    # A registered provider fully owns excluded-tool compaction; the built-in
    # search fold does NOT run (we'd get "search", not our sentinel).
    set_lossless_provider(lambda content: ("<<folded>>", "custom"))
    assert _compact(GREP) == ("<<folded>>", "custom")
    # Authoritative on None too: provider says "leave it" → no built-in fallback.
    set_lossless_provider(lambda content: None)
    assert _compact(GREP) is None


def test_byte_exact_read_gate_runs_before_the_provider_seam(tokenizer):
    """The read gate is OSS's own guarantee, not something a provider can opt out of.

    An external provider is contractually only "information-preserving" (see
    transforms/lossless_provider.py) — that admits json-min, which is exactly the
    rewrite that misses the Edit. And the seam hands over `content` with no tool
    name, so a provider *cannot* recognise a read and protect it itself. So the
    gate sits in front of the seam: a read is never offered to a provider at all.
    Every other excluded tool still reaches it, unchanged — the seam's reach
    narrows for file reads only.
    """
    seen: list[str] = []
    set_lossless_provider(lambda content: (seen.append(content), None)[1])

    for tool in ("Read", "read"):
        seen.clear()
        _run(GREP, tool, tokenizer)
        assert seen == [], f"{tool} content was handed to the provider"

    for tool in ("Grep", "grep", "Glob", "Write", "Edit"):
        seen.clear()
        _run(GREP, tool, tokenizer)
        assert seen, f"provider lost reach for {tool}"


def test_provider_exception_falls_back_to_builtin():
    def boom(content):
        raise RuntimeError("provider blew up")

    set_lossless_provider(boom)
    # Falls back to the built-in fold rather than crashing or passing through raw.
    out, kind = _compact(GREP)
    assert kind == "search" and search_unheading(out) == GREP


# --- excluded path enforces the same provider contract as the general path ----


def _run_excluded_anthropic(tokenizer):
    router = ContentRouter(ContentRouterConfig())
    messages = [
        {"role": "user", "content": "find it"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "Grep", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": GREP}],
        },
    ]
    result = router.apply(messages, tokenizer, compress_user_messages=True)
    return result.messages[2]["content"][0]["content"], result.transforms_applied


def test_excluded_valid_two_tuple_still_applied(tokenizer):
    set_lossless_provider(lambda content: ("compact", "myfold"))
    out, applied = _run_excluded_anthropic(tokenizer)
    assert out == "compact"
    assert "router:excluded:lossless_myfold" in applied


def test_excluded_three_tuple_is_ignored_not_fatal(tokenizer):
    set_lossless_provider(lambda content: ("compact", "k", "extra"))
    out, applied = _run_excluded_anthropic(tokenizer)
    assert out == GREP
    assert not any(t.startswith("router:excluded:lossless_") for t in applied)


def test_excluded_empty_fold_leaves_content_unchanged(tokenizer):
    set_lossless_provider(lambda content: ("  ", "k"))
    out, applied = _run_excluded_anthropic(tokenizer)
    assert out == GREP
    assert not any(t.startswith("router:excluded:lossless_") for t in applied)


def test_excluded_hostile_kind_is_replaced(tokenizer):
    set_lossless_provider(lambda content: ("compact", "BAD LABEL{x=1}" + chr(10)))
    out, applied = _run_excluded_anthropic(tokenizer)
    assert out == "compact"
    labels = [t for t in applied if t.startswith("router:excluded:lossless_")]
    assert labels == ["router:excluded:lossless_provider"]


def test_lossless_mode_verifier_gates_the_provider_fold():
    router = ContentRouter(ContentRouterConfig(lossless=True))

    def raising(original, candidate):
        raise RuntimeError("verifier exploded")

    set_lossless_provider(lambda content: ("folded", "custom"), verifier=lambda o, c: True)
    assert router._lossless_compact_excluded(GREP) == ("folded", "custom")
    for rejecting in (lambda o, c: False, raising):
        set_lossless_provider(lambda content: ("folded", "custom"), verifier=rejecting)
        assert router._lossless_compact_excluded(GREP) is None


def test_review_request_protects_the_code_it_was_sent_with(tokenizer):
    """The model's reply is first sent with the next request, so that request's intent applies."""
    code = "".join(
        f"def step_{i}(values):\n    total = sum(values)\n    return total * {i}\n\n"
        for i in range(60)
    )
    asked = [
        {"role": "user", "content": "Write a Python module."},
        {"role": "assistant", "content": code},
        {"role": "user", "content": "Review that module for edge cases."},
    ]
    later = [*asked, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "Thanks!"}]
    note = {"role": "user", "content": "It targets Python 3.11."}
    note_first = [*asked[:2], note, asked[2]]
    note_last = [*asked, note]
    for messages in (asked, later, note_first, note_last):
        result = ContentRouter(ContentRouterConfig(protect_recent_code=0)).apply(
            messages, tokenizer
        )
        assert result.messages[1]["content"] == code
        assert "router:protected:analysis_context" in result.transforms_applied


def test_analysis_verdict_survives_an_omitted_image_only_turn(tokenizer):
    """Gemini's text view drops image-only turns, which leaves two replies adjacent."""
    code = "".join(
        f"def step_{i}(values):\n    total = sum(values)\n    return total * {i}\n\n"
        for i in range(60)
    )
    image_turn = [
        {"role": "user", "content": "Explain with a Python example."},
        {"role": "assistant", "content": code},
    ]
    later = [
        *image_turn,
        {"role": "assistant", "content": "That is a chart."},
        {"role": "user", "content": "Thanks!"},
    ]
    for messages in (image_turn, later):
        result = ContentRouter(ContentRouterConfig(protect_recent_code=0)).apply(
            messages, tokenizer
        )
        assert "router:protected:analysis_context" in result.transforms_applied


PASTE = "def step(x):\n    return x * 2\n" * 100
REVIEW = {"role": "user", "content": "Review this code"}
NOTE = {"role": "user", "content": "It targets Python 3.11."}


@pytest.mark.parametrize(
    "request_turn",
    [
        [{"role": "user", "content": PASTE}, REVIEW],
        [REVIEW, {"role": "user", "content": PASTE}],
        [{"role": "user", "content": PASTE}, REVIEW, NOTE],
        [{"role": "user", "content": PASTE}, {"role": "system", "content": "Be brief."}, REVIEW],
        [
            {"role": "user", "content": "Load the module."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "fetch", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": PASTE},
            REVIEW,
        ],
    ],
    ids=["review_last", "review_first", "note_last", "system_between", "tool_result"],
)
def test_review_request_protects_code_sent_in_the_same_turn(tokenizer, request_turn):
    """Any user message of the turn can ask, and a neutral later turn changes nothing."""
    later = [
        *request_turn,
        {"role": "assistant", "content": "Looks fine."},
        {"role": "user", "content": "Thanks!"},
    ]
    code_at = next(i for i, m in enumerate(request_turn) if m["content"] == PASTE)
    for messages in (request_turn, later):
        result = ContentRouter(
            ContentRouterConfig(protect_recent_code=0, skip_user_messages=False)
        ).apply(messages, tokenizer)
        assert result.messages[code_at]["content"] == PASTE
        assert "router:protected:analysis_context" in result.transforms_applied


def test_later_review_request_does_not_reach_back_into_an_earlier_turn():
    """The verdict on a paste is final once sent, whatever ends its turn."""
    router = ContentRouter(ContentRouterConfig())
    paste = {"role": "user", "content": PASTE}
    reply = {"role": "assistant", "content": "Saved."}
    assert not router._analysis_intent_when_first_sent([paste], 0)
    assert not router._analysis_intent_when_first_sent([paste, reply, REVIEW], 0)
    # The view left the model turn out, so only the break separates the two.
    assert not router._analysis_intent_when_first_sent([paste, REVIEW], 0, frozenset({1}))
    assert not router._analysis_intent_when_first_sent([REVIEW, paste], 1, frozenset({1}))
