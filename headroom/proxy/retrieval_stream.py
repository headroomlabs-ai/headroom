"""Serve ``headroom_retrieve`` inside OpenAI chat, Responses and Gemini streams.

The proxy compresses tool output into markers and offers ``headroom_retrieve``
so the model can ask for the original. The client never declared that tool,
so a call to it must not reach the client. On Anthropic streams
``MemoryToolStreamFilter`` withholds it; this module does the same for the
other three streaming wire formats.

A ``RetrievalStreamFilter`` sits between one upstream round and the client.
It forwards every frame live except:

* the pieces of a ``headroom_retrieve`` call, which it withholds and records;
* every frame after the round's first client tool call, which it holds until
  the caller knows whether the round continues (a client call the model made
  next to a retrieval has not been run, so the client must not see it);
* the round's closing frames (finish reason, usage, ``[DONE]``,
  ``response.completed``), which it holds until the turn ends.

When the round ended on retrieval calls, ``StreamingMixin`` serves them from
the CCR store, sends the round plus the results upstream as the next request
(still streaming) and feeds that round through ``next_round()``. Every call
the model made gets an answer in that request: client calls get
``NOT_RUN_OUTPUT``. Removing them instead could invalidate a Responses
reasoning item or a Gemini thought signature that the call carries.

The client sees one answer: the visible frames of every round, then the last
round's closing frames with the usage of every round added in.

Frames held back and withheld call pieces are charged against
``max_retained_bytes``; past it the filter drops what it holds and raises
``MemoryToolStreamOverflowError``. The round's own record for the
continuation (its text and items) is not charged: the proxy's SSE buffer cap
already bounds a round.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, ClassVar

from headroom.ccr.tool_calls import (
    NOT_RUN_OUTPUT,
    RESPONSES_CLIENT_CALLS,
    responses_not_run_outputs,
)
from headroom.ccr.tool_injection import CCR_TOOL_NAME
from headroom.proxy.memory_tool_stream import (
    DEFAULT_MAX_RETAINED_BYTES,
    MemoryToolStreamOverflowError,
    _parse_frame,
    _render_frame,
)
from headroom.proxy.sse_byte_buffer_policy import find_sse_event_terminator

logger = logging.getLogger(__name__)


def add_counts(total: dict[str, Any], more: dict[str, Any]) -> dict[str, Any]:
    """``total`` with every integer counter in ``more`` added, nested dicts too."""
    out = dict(total)
    for key, value in more.items():
        if isinstance(value, bool):
            continue
        current = out.get(key)
        if isinstance(value, int):
            base = current if isinstance(current, int) and not isinstance(current, bool) else 0
            out[key] = base + value
        elif isinstance(value, dict):
            out[key] = add_counts(current if isinstance(current, dict) else {}, value)
    return out


def _data_frame(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


class RetrievalStreamFilter:
    """One round of one stream; see the module docstring."""

    # The CCR handler's name for the wire format.
    provider: ClassVar[str]

    def __init__(self, *, continuation: bool = False, max_retained_bytes: int | None = None):
        self.continuation = continuation
        self._max_retained_bytes = (
            DEFAULT_MAX_RETAINED_BYTES if max_retained_bytes is None else max_retained_bytes
        )
        self._buffer = bytearray()
        self._retained = 0
        self._holding = False
        # The round reached its terminal event.
        self.completed = False
        # The round's usage in the wire format's own shape.
        self.usage: dict[str, Any] | None = None

    def feed(self, chunk: bytes) -> list[bytes]:
        """Consume upstream bytes; return the frames to forward now."""
        self._buffer.extend(chunk)
        out: list[bytes] = []
        while (match := find_sse_event_terminator(self._buffer)) is not None:
            idx, terminator_len = match
            frame = bytes(self._buffer[: idx + terminator_len])
            del self._buffer[: idx + terminator_len]
            out.extend(self._route(frame))
        retained = len(self._buffer) + self._retained
        if retained > self._max_retained_bytes:
            self._buffer.clear()
            self._drop_retained()
            raise MemoryToolStreamOverflowError(
                f"retrieval stream filter would retain {retained} bytes "
                f"(limit {self._max_retained_bytes})"
            )
        return out

    def closing_frames(self, *, prior_usage: dict[str, Any]) -> list[bytes]:
        """End the client's answer with this round: held frames, then the tail."""
        frames = self.release_held(drop_client_calls=False)
        hid_only = bool(self.retrieval_calls()) and not self.has_client_calls
        frames.extend(self._tail_frames(prior_usage=prior_usage, hid_only=hid_only))
        if self._buffer:
            # The stream ended mid-frame; it may belong to a withheld call.
            logger.warning(
                "CCR: dropping %d bytes of an unterminated SSE frame at end of stream",
                len(self._buffer),
            )
            self._buffer.clear()
        return frames

    def continuation_body(
        self, body: dict[str, Any], results: dict[str, Any]
    ) -> dict[str, Any] | None:
        """The next upstream request: this round and its tool results appended."""
        raise NotImplementedError

    def error_frame(self, message: str) -> bytes:
        """A client frame reporting that the turn failed."""
        return _data_frame({"error": {"message": message, "type": "api_error"}})

    # Wire-format specifics.

    @property
    def has_client_calls(self) -> bool:
        raise NotImplementedError

    @property
    def delivers_without_retrieval(self) -> bool:
        """Whether the round, its retrievals dropped, still hands the client a usable turn."""
        return self.has_client_calls

    def retrieval_calls(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def release_held(self, *, drop_client_calls: bool) -> list[bytes]:
        raise NotImplementedError

    def next_round(self) -> RetrievalStreamFilter:
        raise NotImplementedError

    def _route(self, frame: bytes) -> list[bytes]:
        raise NotImplementedError

    def _tail_frames(self, *, prior_usage: dict[str, Any], hid_only: bool) -> list[bytes]:
        raise NotImplementedError

    def _drop_retained(self) -> None:
        raise NotImplementedError


class ChatRetrievalFilter(RetrievalStreamFilter):
    """``/v1/chat/completions`` ``chat.completion.chunk`` frames."""

    provider = "openai"

    def __init__(self, *, identity: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # The first round's chunk id and created time; every round's chunks
        # carry them so the client sees one completion.
        self._identity = identity
        # Every tool call by upstream index, assembled from its deltas.
        self._calls: dict[int, dict[str, Any]] = {}
        self._text: list[str] = []
        # Reasoning the provider streamed next to the content; DeepSeek
        # (reasoning_content) and OpenRouter (reasoning, reasoning_details)
        # reject a replayed tool-call turn without it.
        self._reasoning: dict[str, list[Any]] = {}
        self._held: list[tuple[dict[str, Any] | None, bytes]] = []
        self._tail: list[tuple[dict[str, Any] | None, bytes]] = []

    @property
    def has_client_calls(self) -> bool:
        return any(self._is_client(call) for call in self._calls.values())

    @staticmethod
    def _is_client(call: dict[str, Any]) -> bool:
        return bool(call["function"]["name"] != CCR_TOOL_NAME)

    def retrieval_calls(self) -> list[dict[str, Any]]:
        return [call for call in self._calls.values() if not self._is_client(call)]

    def _route(self, frame: bytes) -> list[bytes]:
        _, payload = _parse_frame(frame)
        if payload is None:
            if b"[DONE]" in frame:
                self._tail.append((None, frame))
                return []
            return self._out(None, frame)
        if self._identity is None:
            self._identity = {k: payload[k] for k in ("id", "created") if k in payload}
        elif any(payload.get(k, v) != v for k, v in self._identity.items()):
            payload = {**payload, **{k: v for k, v in self._identity.items() if k in payload}}
            frame = _data_frame(payload)
        if isinstance(payload.get("usage"), dict):
            self.usage = payload["usage"]
        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            if choices == [] and self.usage is not None:
                self._tail.append((payload, frame))
                return []
            return self._out(payload, frame)
        choice = choices[0] if isinstance(choices[0], dict) else {}
        delta = dict(choice.get("delta") or {})
        changed = False
        if self.continuation and "role" in delta:
            # The client's message is already open.
            delta.pop("role")
            changed = True
        if isinstance(delta.get("content"), str):
            self._text.append(delta["content"])
        for key in ("reasoning_content", "reasoning"):
            if isinstance(delta.get(key), str):
                self._reasoning.setdefault(key, []).append(delta[key])
        if isinstance(delta.get("reasoning_details"), list):
            self._reasoning.setdefault("reasoning_details", []).extend(delta["reasoning_details"])
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            client_deltas = [tc for tc in tool_calls if self._record_call(tc)]
            if len(client_deltas) != len(tool_calls):
                changed = True
                if client_deltas:
                    delta["tool_calls"] = client_deltas
                else:
                    delta.pop("tool_calls")
            if client_deltas:
                self._holding = True
        finish = choice.get("finish_reason")
        visible = any(value not in (None, "", []) for value in delta.values())
        if finish:
            self.completed = True
            tail_choice = {**choice, "delta": {}}
            if visible:
                # Keep what the frame carried apart from its finish reason.
                body = {**payload, "choices": [{**choice, "delta": delta, "finish_reason": None}]}
                body.pop("usage", None)
                out = self._out(body, _data_frame(body))
                tail = {**payload, "choices": [tail_choice]}
                self._tail.append((tail, _data_frame(tail)))
                return out
            if changed:
                tail = {**payload, "choices": [tail_choice]}
                self._tail.append((tail, _data_frame(tail)))
            else:
                self._tail.append((payload, frame))
            self._retained += len(frame)
            return []
        if not changed:
            return self._out(payload, frame)
        if not visible:
            return []
        body = {**payload, "choices": [{**choice, "delta": delta}]}
        return self._out(body, _data_frame(body))

    def _record_call(self, tool_call: Any) -> bool:
        """Fold one tool-call delta into its call; True when it is a client call."""
        if not isinstance(tool_call, dict) or not isinstance(tool_call.get("index"), int):
            return True
        index = tool_call["index"]
        function = tool_call.get("function") or {}
        call = self._calls.get(index)
        if call is None:
            call = {
                "id": "",
                "type": "function",
                "function": {"name": function.get("name") or "", "arguments": ""},
            }
            self._calls[index] = call
        if tool_call.get("id"):
            call["id"] = tool_call["id"]
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            call["function"]["arguments"] += arguments
            self._retained += len(arguments)
        return self._is_client(call)

    def _out(self, payload: dict[str, Any] | None, frame: bytes) -> list[bytes]:
        if self._holding:
            self._held.append((payload, frame))
            self._retained += len(frame)
            return []
        return [frame]

    def release_held(self, *, drop_client_calls: bool) -> list[bytes]:
        # Client calls go out numbered from 0 in call order, as if the
        # withheld retrievals had never been there.
        client_index = {
            index: position
            for position, index in enumerate(
                i for i, call in sorted(self._calls.items()) if self._is_client(call)
            )
        }
        frames: list[bytes] = []
        for payload, frame in self._held:
            delta = _chat_delta(payload)
            if delta is None or not isinstance(delta.get("tool_calls"), list):
                frames.append(frame)
                continue
            if drop_client_calls:
                rest = {k: v for k, v in delta.items() if k != "tool_calls"}
                if any(value not in (None, "", []) for value in rest.values()):
                    frames.append(_data_frame(_with_delta(payload, rest)))
                continue
            renumbered = [
                {**tc, "index": client_index.get(tc.get("index"), tc.get("index"))}
                for tc in delta["tool_calls"]
            ]
            if renumbered == delta["tool_calls"]:
                frames.append(frame)
            else:
                frames.append(
                    _data_frame(_with_delta(payload, {**delta, "tool_calls": renumbered}))
                )
        self._held.clear()
        self._holding = False
        return frames

    def _tail_frames(self, *, prior_usage: dict[str, Any], hid_only: bool) -> list[bytes]:
        frames: list[bytes] = []
        for payload, frame in self._tail:
            if payload is None:
                frames.append(frame)
                continue
            rendered = payload
            choices = payload.get("choices")
            if (
                hid_only
                and isinstance(choices, list)
                and len(choices) == 1
                and isinstance(choices[0], dict)
                and choices[0].get("finish_reason") == "tool_calls"
            ):
                # The only calls were withheld: the client has none to run.
                rendered = {**rendered, "choices": [{**choices[0], "finish_reason": "stop"}]}
            if prior_usage and isinstance(payload.get("usage"), dict):
                rendered = {**rendered, "usage": add_counts(payload["usage"], prior_usage)}
            frames.append(frame if rendered is payload else _data_frame(rendered))
        self._tail.clear()
        return frames

    def continuation_body(
        self, body: dict[str, Any], results: dict[str, Any]
    ) -> dict[str, Any] | None:
        messages = body.get("messages")
        tool_results = results.get("_openai_tool_results")
        if not isinstance(messages, list) or not isinstance(tool_results, list):
            return None
        calls = [call for _, call in sorted(self._calls.items())]
        reasoning = {
            key: parts if key == "reasoning_details" else "".join(parts)
            for key, parts in self._reasoning.items()
        }
        assistant = {
            "role": "assistant",
            "content": "".join(self._text) or None,
            **reasoning,
            "tool_calls": calls,
        }
        not_run = [
            {"role": "tool", "tool_call_id": call["id"], "content": NOT_RUN_OUTPUT}
            for call in calls
            if self._is_client(call)
        ]
        return {**body, "messages": [*messages, assistant, *tool_results, *not_run]}

    def next_round(self) -> RetrievalStreamFilter:
        return ChatRetrievalFilter(
            continuation=True, identity=self._identity, max_retained_bytes=self._max_retained_bytes
        )

    def _drop_retained(self) -> None:
        self._held.clear()
        self._tail.clear()
        self._calls.clear()


def _chat_delta(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    choices = payload.get("choices") if payload else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None
    delta = choices[0].get("delta")
    return delta if isinstance(delta, dict) else None


def _with_delta(payload: dict[str, Any] | None, delta: dict[str, Any]) -> dict[str, Any]:
    assert payload is not None
    return {**payload, "choices": [{**payload["choices"][0], "delta": delta}]}


_RESPONSES_TERMINAL = ("response.completed", "response.incomplete", "response.failed")


class _ResponsesCarry:
    """What later Responses rounds continue from."""

    def __init__(self) -> None:
        # Client-side output_index of the next visible item.
        self.next_index = 0
        # Every output item the client has been shown, in its order.
        self.visible_items: list[dict[str, Any]] = []
        # Added to a continuation round's sequence numbers.
        self.sequence_offset = 0
        self.last_sequence = -1


class ResponsesRetrievalFilter(RetrievalStreamFilter):
    """``/v1/responses`` semantic events."""

    provider = "openai_responses"

    def __init__(self, *, carry: _ResponsesCarry | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._carry = carry or _ResponsesCarry()
        # Withheld headroom_retrieve items by upstream output_index.
        self._hidden: dict[int, dict[str, Any]] = {}
        self._hidden_done: set[int] = set()
        self._client_calls: set[int] = set()
        self._index_map: dict[int, int] = {}
        self._done_items: dict[int, dict[str, Any]] = {}
        self._held: list[tuple[dict[str, Any] | None, bytes, int | None]] = []
        self._tail: list[tuple[str, dict[str, Any], bytes]] = []
        self._final_output: list[Any] | None = None
        self._dropped_any = False

    @property
    def has_client_calls(self) -> bool:
        return bool(self._client_calls)

    def retrieval_calls(self) -> list[dict[str, Any]]:
        return [self._hidden[i] for i in sorted(self._hidden) if i in self._hidden_done]

    def _route(self, frame: bytes) -> list[bytes]:
        event_name, payload = _parse_frame(frame)
        if payload is None or event_name is None:
            return self._out(None, frame, None)
        kind = payload.get("type") or event_name
        sequence = payload.get("sequence_number")
        if isinstance(sequence, int):
            self._carry.last_sequence = max(
                self._carry.last_sequence, sequence + self._carry.sequence_offset
            )
        if kind in ("response.created", "response.in_progress"):
            return [] if self.continuation else [frame]
        if kind in _RESPONSES_TERMINAL:
            response = payload.get("response") or {}
            self.completed = kind == "response.completed"
            if isinstance(response.get("usage"), dict):
                self.usage = response["usage"]
            if isinstance(response.get("output"), list):
                self._final_output = response["output"]
            self._tail.append((event_name, payload, frame))
            self._retained += len(frame)
            return []
        index = payload.get("output_index")
        if not isinstance(index, int):
            return self._out(payload, frame, None)
        if kind == "response.output_item.added":
            item = payload.get("item") or {}
            if item.get("type") == "function_call" and item.get("name") == CCR_TOOL_NAME:
                self._hidden[index] = dict(item)
                self._retained += len(frame)
                return []
            if item.get("type") in RESPONSES_CLIENT_CALLS:
                self._client_calls.add(index)
                self._holding = True
        if index in self._hidden:
            if kind == "response.output_item.done" and isinstance(payload.get("item"), dict):
                self._hidden[index] = payload["item"]
                self._hidden_done.add(index)
            self._retained += len(frame)
            return []
        if kind == "response.output_item.done" and isinstance(payload.get("item"), dict):
            self._done_items[index] = payload["item"]
        return self._out(payload, frame, index)

    def _out(self, payload: dict[str, Any] | None, frame: bytes, index: int | None) -> list[bytes]:
        if self._holding and (index is None or index not in self._index_map):
            self._held.append((payload, frame, index))
            self._retained += len(frame)
            return []
        return [self._client_frame(payload, frame, index)]

    def _client_frame(
        self, payload: dict[str, Any] | None, frame: bytes, index: int | None
    ) -> bytes:
        if payload is None:
            return frame
        if index is not None and index not in self._index_map:
            self._index_map[index] = self._carry.next_index
            self._carry.next_index += 1
        if payload.get("type") == "response.output_item.done" and index is not None:
            item = payload.get("item")
            if isinstance(item, dict):
                self._carry.visible_items.append(item)
        rendered = dict(payload)
        if index is not None:
            rendered["output_index"] = self._index_map[index]
        sequence = payload.get("sequence_number")
        if isinstance(sequence, int):
            rendered["sequence_number"] = sequence + self._carry.sequence_offset
        if rendered == payload:
            return frame
        return _render_frame(str(rendered.get("type")), rendered)

    def release_held(self, *, drop_client_calls: bool) -> list[bytes]:
        frames: list[bytes] = []
        for payload, frame, index in self._held:
            if drop_client_calls and index in self._client_calls:
                self._dropped_any = True
                continue
            frames.append(self._client_frame(payload, frame, index))
        self._held.clear()
        self._holding = False
        return frames

    def _tail_frames(self, *, prior_usage: dict[str, Any], hid_only: bool) -> list[bytes]:
        rewrite = bool(self._hidden) or self.continuation or self._dropped_any
        frames: list[bytes] = []
        for event_name, payload, frame in self._tail:
            response = payload.get("response")
            if not isinstance(response, dict) or not (rewrite or prior_usage):
                frames.append(self._client_frame(payload, frame, None))
                continue
            response = dict(response)
            if rewrite:
                response["output"] = list(self._carry.visible_items)
            if prior_usage and isinstance(response.get("usage"), dict):
                response["usage"] = add_counts(response["usage"], prior_usage)
            rendered = {**payload, "response": response}
            sequence = payload.get("sequence_number")
            if isinstance(sequence, int):
                rendered["sequence_number"] = sequence + self._carry.sequence_offset
            frames.append(_render_frame(event_name, rendered))
        self._tail.clear()
        return frames

    def continuation_body(
        self, body: dict[str, Any], results: dict[str, Any]
    ) -> dict[str, Any] | None:
        items = body.get("input")
        outputs = results.get("_openai_responses_tool_results")
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        if not isinstance(items, list) or not isinstance(outputs, list):
            return None
        round_output = (
            self._final_output
            if self._final_output
            else [
                self._done_items.get(i) or self._hidden[i]
                for i in sorted({*self._done_items, *self._hidden})
            ]
        )
        if body.get("store") is False:
            # Unstored reasoning is replayable only with its encrypted content.
            from headroom.proxy.handlers.openai import _responses_stateless_output_items

            round_output = _responses_stateless_output_items(round_output)
        not_run = responses_not_run_outputs(round_output)
        if not_run is None:
            return None
        return {**body, "input": [*items, *round_output, *outputs, *not_run]}

    def error_frame(self, message: str) -> bytes:
        return _render_frame(
            "error",
            {
                "type": "error",
                "code": "api_error",
                "message": message,
                "sequence_number": self._carry.last_sequence + 1,
            },
        )

    def next_round(self) -> RetrievalStreamFilter:
        self._carry.sequence_offset = self._carry.last_sequence + 1
        return ResponsesRetrievalFilter(
            carry=self._carry, continuation=True, max_retained_bytes=self._max_retained_bytes
        )

    def _drop_retained(self) -> None:
        self._held.clear()
        self._tail.clear()
        self._hidden.clear()


class GeminiRetrievalFilter(RetrievalStreamFilter):
    """``:streamGenerateContent?alt=sse`` ``GenerateContentResponse`` frames."""

    provider = "google"

    def __init__(self, *, model: str = "", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model = model
        # Every part of the round, in order, for the continuation's model turn.
        self._parts: list[dict[str, Any]] = []
        self._calls: list[dict[str, Any]] = []
        self._client_calls: list[dict[str, Any]] = []
        self._held: list[tuple[dict[str, Any], bytes]] = []
        self._tail: list[tuple[dict[str, Any], bytes]] = []

    @property
    def has_client_calls(self) -> bool:
        return bool(self._client_calls)

    @property
    def delivers_without_retrieval(self) -> bool:
        # Gemini 3 rejects a replayed turn whose first call lacks the thought
        # signature; a hidden retrieval may carry the only one. Gemini 2.5 and
        # earlier replay an unsigned first call.
        if not self._client_calls:
            return False
        if not _gemini_replay_requires_signature(self._model):
            return True
        signed_retrieval = any("thoughtSignature" in call for call in self._calls)
        return not signed_retrieval or "thoughtSignature" in self._client_calls[0]

    def retrieval_calls(self) -> list[dict[str, Any]]:
        return list(self._calls)

    def _route(self, frame: bytes) -> list[bytes]:
        _, payload = _parse_frame(frame)
        if payload is None:
            return self._out(None, frame)
        if isinstance(payload.get("usageMetadata"), dict):
            self.usage = payload["usageMetadata"]
        candidates = payload.get("candidates")
        if not candidates and isinstance(payload.get("usageMetadata"), dict):
            # A usage-only frame (candidates absent or []) closes the round
            # like the finish chunk does.
            self._tail.append((payload, frame))
            self._retained += len(frame)
            return []
        if not isinstance(candidates, list) or len(candidates) != 1:
            return self._out(payload, frame)
        candidate = candidates[0] if isinstance(candidates[0], dict) else {}
        content, parts = _content_parts(candidate)
        kept: list[Any] = []
        for part in parts:
            if not isinstance(part, dict):
                kept.append(part)
                continue
            self._parts.append(part)
            call = part.get("functionCall")
            if isinstance(call, dict) and call.get("name") == CCR_TOOL_NAME:
                self._calls.append(part)
                self._retained += len(json.dumps(part))
                continue
            if isinstance(call, dict):
                self._client_calls.append(part)
                self._holding = True
            kept.append(part)
        if len(kept) != len(parts):
            payload = _with_parts(payload, candidate, content, kept)
            frame = _data_frame(payload)
        if candidate.get("finishReason"):
            self.completed = True
            self._tail.append((payload, frame))
            self._retained += len(frame)
            return []
        if not kept and len(parts):
            return []
        return self._out(payload, frame)

    def _out(self, payload: dict[str, Any] | None, frame: bytes) -> list[bytes]:
        if self._holding:
            self._held.append((payload or {}, frame))
            self._retained += len(frame)
            return []
        return [frame]

    def release_held(self, *, drop_client_calls: bool) -> list[bytes]:
        frames: list[bytes] = []
        for payload, frame in self._held:
            if drop_client_calls:
                frame = self._without_calls(payload, frame)
            if frame:
                frames.append(frame)
        self._held.clear()
        self._holding = False
        if drop_client_calls:
            # The round continues, so its closing chunk is not the end of the
            # answer; keep its text and drop its finish reason and usage.
            for payload, _ in self._tail:
                if not payload.get("candidates"):
                    continue  # this round's usage; the last round's frame carries the sum
                candidate = payload["candidates"][0]
                rest = {k: v for k, v in candidate.items() if k != "finishReason"}
                body = {
                    k: v for k, v in payload.items() if k not in ("usageMetadata", "candidates")
                }
                trimmed = self._without_calls({**body, "candidates": [rest]}, b"")
                if trimmed:
                    frames.append(trimmed)
            self._tail.clear()
        return frames

    @staticmethod
    def _without_calls(payload: dict[str, Any], frame: bytes) -> bytes:
        """``frame`` without functionCall parts; empty when nothing is left."""
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 1:
            return frame
        candidate = candidates[0]
        content, parts = _content_parts(candidate)
        kept = [p for p in parts if not (isinstance(p, dict) and "functionCall" in p)]
        if not kept:
            return b""
        if len(kept) == len(parts) and frame:
            return frame
        return _data_frame(_with_parts(payload, candidate, content, kept))

    def _tail_frames(self, *, prior_usage: dict[str, Any], hid_only: bool) -> list[bytes]:
        frames: list[bytes] = []
        # Gemini repeats the running usage on several closing frames; the
        # earlier rounds are added once, to the last of them.
        last_usage = max(
            (i for i, (p, _) in enumerate(self._tail) if isinstance(p.get("usageMetadata"), dict)),
            default=-1,
        )
        for i, (payload, frame) in enumerate(self._tail):
            usage = payload.get("usageMetadata")
            if prior_usage and i == last_usage and isinstance(usage, dict):
                frames.append(
                    _data_frame({**payload, "usageMetadata": add_counts(usage, prior_usage)})
                )
            else:
                frames.append(frame)
        self._tail.clear()
        return frames

    def continuation_body(
        self, body: dict[str, Any], results: dict[str, Any]
    ) -> dict[str, Any] | None:
        contents = body.get("contents")
        result_parts = results.get("parts")
        if not isinstance(contents, list) or not isinstance(result_parts, list):
            return None
        if len(result_parts) != len(self._calls):
            return None
        # One response per call, in call order: Gemini pairs ID-less parallel
        # calls with their responses by position.
        retrieved = iter(result_parts)
        responses = []
        for part in self._parts:
            call = part.get("functionCall")
            if not isinstance(call, dict):
                continue
            if call.get("name") == CCR_TOOL_NAME:
                responses.append(next(retrieved))
                continue
            response: dict[str, Any] = {
                "name": call.get("name"),
                "response": {"error": NOT_RUN_OUTPUT},
            }
            if call.get("id"):
                response = {"id": call["id"], **response}
            responses.append({"functionResponse": response})
        model_turn = {"role": "model", "parts": _merge_text_parts(self._parts)}
        user_turn = {"role": "user", "parts": responses}
        return {**body, "contents": [*contents, model_turn, user_turn]}

    def next_round(self) -> RetrievalStreamFilter:
        return GeminiRetrievalFilter(
            model=self._model, continuation=True, max_retained_bytes=self._max_retained_bytes
        )

    def _drop_retained(self) -> None:
        self._held.clear()
        self._tail.clear()
        self._parts.clear()


def _content_parts(candidate: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
    """A Gemini candidate's ``content`` and its ``parts``, empty when malformed."""
    content = candidate.get("content")
    if not isinstance(content, dict):
        return {}, []
    parts = content.get("parts")
    return content, parts if isinstance(parts, list) else []


def _with_parts(
    payload: dict[str, Any], candidate: dict[str, Any], content: dict[str, Any], parts: list[Any]
) -> dict[str, Any]:
    return {**payload, "candidates": [{**candidate, "content": {**content, "parts": parts}}]}


def _merge_text_parts(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join runs of plain streamed text parts; keep every other part as sent."""
    merged: list[dict[str, Any]] = []
    for part in parts:
        if set(part) == {"text"} and merged and set(merged[-1]) == {"text"}:
            merged[-1] = {"text": merged[-1]["text"] + part["text"]}
        else:
            merged.append(part)
    return merged


_FILTERS: dict[str, type[RetrievalStreamFilter]] = {
    "chat": ChatRetrievalFilter,
    "responses": ResponsesRetrievalFilter,
    "gemini": GeminiRetrievalFilter,
}


def _gemini_replay_requires_signature(model: str) -> bool:
    """Whether ``model`` rejects a replayed first function call without its
    thought signature: Gemini 3 and later do, and so does an unknown model."""
    return re.match(r"(models/)?gemini-[12](\.|-)", model) is None


def retrieval_filter_for(sse_dialect: str, model: str = "") -> RetrievalStreamFilter | None:
    """The first-round filter for a stream's dialect, or None if unsupported."""
    if sse_dialect == "gemini":
        return GeminiRetrievalFilter(model=model)
    filter_class = _FILTERS.get(sse_dialect)
    return filter_class() if filter_class is not None else None


def _marker_probe() -> Any:
    from headroom.ccr.tool_injection import CCRToolInjector

    return CCRToolInjector(provider="openai", inject_tool=False, inject_system_instructions=False)


def body_carries_ccr_marker(value: Any) -> bool:
    """Whether ``value`` (any request field) contains a CCR marker, by shape alone.

    No ownership check: an expired hash can still draw a retrieval call once
    the tool is resident, and only a continuation round can answer it.
    """
    return bool(_marker_probe().marker_hashes(json.dumps(value, ensure_ascii=False)))


def restore_unredeemable_markers(
    sent: list[Any], originals: Any, *, endpoint: str, request_id: str
) -> list[Any]:
    """``sent`` with each item that gained a CCR marker put back as the client sent it.

    Returns ``sent`` itself when nothing changed.

    For a request that cannot answer ``headroom_retrieve`` (see the callers
    for which), a marker is a lossy cut the model can never undo, so the item
    goes out uncompressed instead. Items are matched by position; when another
    transform changed the count, nothing is restored and a warning is logged.
    """
    if not isinstance(originals, list):
        return sent
    probe = _marker_probe()

    def carries_marker(item: Any) -> bool:
        return bool(probe.marker_hashes(json.dumps(item, ensure_ascii=False)))

    if len(sent) != len(originals):
        # Another transform (a rolling-window trim) changed the item count, so
        # the client's list is no longer a safe substitute for any of them.
        if any(map(carries_marker, sent)):
            logger.warning(
                "[%s] CCR: %s stream cannot answer headroom_retrieve and its items no "
                "longer line up with the client's; markers go out unredeemable",
                request_id,
                endpoint,
            )
        return sent
    restored = [
        original if item != original and carries_marker(item) else item
        for item, original in zip(sent, originals, strict=True)
    ]
    changed = sum(1 for a, b in zip(sent, restored, strict=True) if a is not b)
    if not changed:
        return sent
    logger.info(
        "[%s] CCR: %s cannot answer headroom_retrieve; forwarding %d compressed "
        "item(s) as the client sent them",
        request_id,
        endpoint,
        changed,
    )
    return restored
