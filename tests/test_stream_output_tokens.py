"""Output tokens must be counted from the stream's text, not its wire size.

When an upstream sends no usage chunk, the proxy estimated output tokens as
``total_bytes // 40`` over the RAW SSE WIRE — ``data:`` prefixes, JSON
envelopes, ``role``/``finish_reason``/``id``/``model`` fields and blank-line
framing all included. From a field log (Copilot Chat, 0.36.x):

    Could not parse output_tokens from SSE, estimating 8 from 334 bytes

The divisor is a fudge for "bytes per token including framing", so the error
tracked how chattily the answer was chunked rather than how long it was: the
same answer split into more deltas scores higher purely for being split.

GitHub's Copilot CAPI is one of the upstreams that omits the usage chunk, so
this was every Copilot turn's output number — and output tokens feed the
output-shaping savings estimate and the cost model.
"""

from __future__ import annotations

import json

import pytest

from headroom.proxy import stream_output_tokens
from headroom.proxy.handlers.streaming import StreamingMixin
from headroom.proxy.stream_output_tokens import TEXT_CHARS_PER_TOKEN, WIRE_BYTES_PER_TOKEN


class _Recorder(stream_output_tokens.StreamOutputCounter):
    """The real counter, also keeping the text it counted."""

    def __init__(self) -> None:
        super().__init__()
        self.text = ""

    def add(self, event: dict) -> None:
        super().add(event)
        self.text += "".join(stream_output_tokens.event_text(event))


def _counted(sse: str) -> _Recorder:
    """Run ``sse`` through the proxy's own streaming parser, in small chunks."""
    counter = _Recorder()
    state = {"sse_buffer": bytearray(), "output_counter": counter}
    wire = sse.encode()
    for start in range(0, len(wire), 7):
        state["sse_buffer"].extend(wire[start : start + 7])
        StreamingMixin()._parse_sse_usage_from_buffer(state, "openai")
    assert counter.text_chars == len(counter.text)
    return counter


def extract_stream_text(sse: str) -> str:
    return _counted(sse).text


def estimate_output_tokens(*, sse_text: str, total_bytes: int, body: object = None):
    return stream_output_tokens.estimate_output_tokens(
        _counted(sse_text), total_bytes=total_bytes, body=body
    )


def _sse(*objs: dict, done: bool = True) -> str:
    out = "".join(f"data: {json.dumps(o)}\n\n" for o in objs)
    return out + ("data: [DONE]\n\n" if done else "")


def _chat_delta(text: str) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


# --------------------------------------------------------------------------- #
# Extraction, per surface
# --------------------------------------------------------------------------- #
def test_openai_chat_deltas() -> None:
    sse = _sse(
        {"choices": [{"delta": {"role": "assistant"}}]},
        _chat_delta("Hello "),
        _chat_delta("world"),
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    )
    assert extract_stream_text(sse) == "Hello world"


def test_anthropic_content_block_deltas() -> None:
    sse = _sse(
        {"type": "message_start", "message": {"id": "msg_1"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "abc"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "def"}},
        {"type": "message_stop"},
        done=False,
    )
    assert extract_stream_text(sse) == "abcdef"


def test_openai_responses_deltas() -> None:
    sse = _sse(
        {"type": "response.output_text.delta", "delta": "part one "},
        {"type": "response.output_text.delta", "delta": "part two"},
    )
    assert extract_stream_text(sse) == "part one part two"


def test_reasoning_and_tool_arguments_are_billed_output_too() -> None:
    """Omitting these under-counts exactly the most expensive turns."""
    sse = _sse(
        {"choices": [{"delta": {"reasoning_content": "thinking hard"}}]},
        {"choices": [{"delta": {"tool_calls": [{"function": {"arguments": '{"path":"a.py"}'}}]}}]},
    )
    text = extract_stream_text(sse)
    assert "thinking hard" in text
    assert '{"path":"a.py"}' in text


def test_anthropic_thinking_and_partial_json() -> None:
    sse = _sse(
        {"type": "content_block_delta", "delta": {"thinking": "plan"}},
        {"type": "content_block_delta", "delta": {"partial_json": '{"a":1}'}},
        done=False,
    )
    assert extract_stream_text(sse) == 'plan{"a":1}'


# --------------------------------------------------------------------------- #
# Malformed input must never raise — this runs on the response path
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "sse",
    [
        "",
        "data: not-json\n\n",
        "data: [DONE]\n\n",
        "garbage without data prefix\n\n",
        'data: {"choices": "not-a-list"}\n\n',
        'data: {"choices": [null]}\n\n',
        'data: {"choices": [{"delta": null}]}\n\n',
        'data: {"choices": [{"delta": {"content": 42}}]}\n\n',
        'data: {"type": "content_block_delta", "delta": "not-a-dict"}\n\n',
        "data:\n\n",
    ],
)
def test_malformed_streams_yield_empty_not_an_exception(sse: str) -> None:
    assert extract_stream_text(sse) == ""


def test_multi_line_data_fields_concatenate() -> None:
    """Per the SSE spec, and real streams do it."""
    payload = json.dumps(_chat_delta("joined"))
    # The spec joins the lines with a newline, so split between JSON tokens.
    split = payload.index("[")
    sse = f"data: {payload[:split]}\ndata: {payload[split:]}\n\n"
    assert extract_stream_text(sse) == "joined"


@pytest.mark.parametrize("newline", ["\r\n", "\r"], ids=["crlf", "cr"])
def test_crlf_and_cr_framed_streams_are_parsed(newline: str) -> None:
    """SSE allows CRLF and bare CR line endings; the proxy forwards both (#649)."""
    lf = _sse(
        _chat_delta("Hello world, " * 20),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
    )
    sse = lf.replace("\n", newline)

    assert extract_stream_text(sse) == extract_stream_text(lf) == "Hello world, " * 20
    assert estimate_output_tokens(
        sse_text=sse, total_bytes=len(sse.encode()), body={"max_tokens": 64}
    ) == (64, "exact_ceiling")
    assert estimate_output_tokens(sse_text=sse, total_bytes=len(sse.encode())) == (
        len("Hello world, " * 20) // TEXT_CHARS_PER_TOKEN,
        "estimated_text",
    )


# --------------------------------------------------------------------------- #
# The estimate itself
# --------------------------------------------------------------------------- #
def test_text_beats_the_wire_heuristic_on_the_reported_shape() -> None:
    """A chunky stream: framing dominates the wire, so bytes//40 misreads it."""
    sse = _sse(*[_chat_delta(w) for w in ("The ", "quick ", "brown ", "fox ", "jumps")])
    total_bytes = len(sse.encode())

    tokens, source = estimate_output_tokens(sse_text=sse, total_bytes=total_bytes)

    assert source == "estimated_text"
    # "The quick brown fox jumps" is 25 chars -> 6 tokens.
    assert tokens == len("The quick brown fox jumps") // TEXT_CHARS_PER_TOKEN
    # The old estimator scored this stream far higher purely for its framing.
    assert total_bytes // WIRE_BYTES_PER_TOKEN > tokens


def test_chunking_no_longer_changes_the_answer() -> None:
    """Same text, different delta split — the count must not move."""
    text = "identical content across both streams"
    one = _sse(_chat_delta(text))
    many = _sse(*[_chat_delta(c) for c in text])

    a, _ = estimate_output_tokens(sse_text=one, total_bytes=len(one.encode()))
    b, _ = estimate_output_tokens(sse_text=many, total_bytes=len(many.encode()))

    assert a == b
    # And the wire-based estimator would have disagreed wildly.
    assert len(one.encode()) // WIRE_BYTES_PER_TOKEN != len(many.encode()) // WIRE_BYTES_PER_TOKEN


def test_a_short_answer_is_never_recorded_as_zero() -> None:
    sse = _sse(_chat_delta("OK"))
    tokens, source = estimate_output_tokens(sse_text=sse, total_bytes=len(sse.encode()))
    assert source == "estimated_text"
    assert tokens == 1


def test_falls_back_to_bytes_when_no_text_is_recoverable() -> None:
    """The upstream-error path reaches here with no stream text at all."""
    tokens, source = estimate_output_tokens(sse_text="", total_bytes=800)
    assert source == "estimated_bytes"
    assert tokens == 800 // WIRE_BYTES_PER_TOKEN


def test_negative_or_zero_bytes_are_safe() -> None:
    assert estimate_output_tokens(sse_text="", total_bytes=0) == (0, "estimated_bytes")
    assert estimate_output_tokens(sse_text="", total_bytes=-5) == (0, "estimated_bytes")


# --------------------------------------------------------------------------- #
# A turn stopped by its output ceiling is counted exactly, never estimated.
#
# Measured against Anthropic while probing echo ratios: a Write tool call cut
# off by ``max_tokens`` billed 1500 output tokens and left ~45 characters of
# recoverable stream text. Tool arguments stream as ``input_json_delta``
# fragments, and an upstream that stops mid-object drops the incomplete
# remainder rather than emit unparseable JSON. The text rung reads that as ~11
# tokens: a 100x under-count, on the most expensive turns there are. Repeated
# at two ceilings, both exact:
#
#     max_tokens=1500  -> usage.output_tokens=1500
#     max_tokens=4096  -> usage.output_tokens=4096
#
# Which is the fix: the ceiling is denominated in output tokens, so a turn that
# stopped because it hit the ceiling produced exactly that many.
# --------------------------------------------------------------------------- #


def _truncated_anthropic_tool_call() -> str:
    """An Anthropic tool call whose arguments were cut off mid-JSON."""
    return _sse(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "Write", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"path"'},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": ': "a/b.py"'},
        },
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}},
        {"type": "message_stop"},
        done=False,
    )


def test_truncated_tool_call_is_counted_from_the_ceiling_not_the_text() -> None:
    sse = _truncated_anthropic_tool_call()
    tokens, source = estimate_output_tokens(
        sse_text=sse, total_bytes=len(sse.encode()), body={"max_tokens": 1500}
    )
    assert source == "exact_ceiling"
    assert tokens == 1500

    # What the text rung would have said, and why it cannot be trusted here.
    text_tokens, text_source = estimate_output_tokens(sse_text=sse, total_bytes=len(sse.encode()))
    assert text_source == "estimated_text"
    assert text_tokens < 50


def test_openai_chat_length_finish_reason_uses_max_completion_tokens() -> None:
    sse = _sse(
        _chat_delta("partial answer that ran out of room"),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
    )
    tokens, source = estimate_output_tokens(
        sse_text=sse, total_bytes=len(sse.encode()), body={"max_completion_tokens": 900}
    )
    assert (tokens, source) == (900, "exact_ceiling")


def test_openai_responses_incomplete_uses_max_output_tokens() -> None:
    sse = _sse(
        {"type": "response.output_text.delta", "delta": "cut off"},
        {
            "type": "response.incomplete",
            "response": {"incomplete_details": {"reason": "max_output_tokens"}},
        },
    )
    tokens, source = estimate_output_tokens(
        sse_text=sse, total_bytes=len(sse.encode()), body={"max_output_tokens": 256}
    )
    assert (tokens, source) == (256, "exact_ceiling")


def test_a_turn_that_finished_normally_still_counts_its_text() -> None:
    """The new rung must not swallow the common case."""
    sse = _sse(
        _chat_delta("a complete answer "),
        _chat_delta("that stopped on its own"),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    )
    tokens, source = estimate_output_tokens(
        sse_text=sse, total_bytes=len(sse.encode()), body={"max_tokens": 4096}
    )
    assert source == "estimated_text"
    assert tokens == len(extract_stream_text(sse)) // TEXT_CHARS_PER_TOKEN


def test_ceiling_rung_falls_through_when_the_body_does_not_carry_one() -> None:
    """A truncated turn with no usable ceiling must degrade, not guess."""
    sse = _truncated_anthropic_tool_call()
    for body in (None, {}, {"max_tokens": 0}, {"max_tokens": "1500"}):
        _, source = estimate_output_tokens(sse_text=sse, total_bytes=len(sse.encode()), body=body)
        assert source == "estimated_text", body


def test_boolean_ceiling_is_not_mistaken_for_a_token_count() -> None:
    """``bool`` is an ``int`` subclass; ``max_tokens: True`` is not 1 token."""
    sse = _truncated_anthropic_tool_call()
    _, source = estimate_output_tokens(
        sse_text=sse, total_bytes=len(sse.encode()), body={"max_tokens": True}
    )
    assert source == "estimated_text"


@pytest.mark.parametrize(
    "event",
    [
        {"choices": [{"delta": {}, "finish_reason": ["length"]}]},
        {"response": {"incomplete_details": {"reason": {"max_output_tokens": 1}}}},
    ],
)
def test_malformed_stop_reasons_are_ignored(event: dict) -> None:
    assert _counted(_sse(event)).hit_ceiling is False


def test_a_per_choice_ceiling_is_not_the_total_of_several_choices() -> None:
    """``max_completion_tokens`` limits each choice; usage covers all of them."""
    sse = _sse(
        {"choices": [{"index": 0, "delta": {"content": "a" * 400}, "finish_reason": "length"}]},
        {"choices": [{"index": 1, "delta": {"content": "b" * 400}, "finish_reason": "length"}]},
    )
    body = {"max_completion_tokens": 100, "n": 2}
    assert estimate_output_tokens(sse_text=sse, total_bytes=len(sse), body=body) == (
        200,
        "estimated_text",
    )
