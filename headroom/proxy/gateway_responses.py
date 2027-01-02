"""The OpenAI Responses wire shape on the gateway turn.

``POST /v1/compress`` grew up on two shapes that both carry a ``messages``
list: Anthropic Messages and OpenAI Chat Completions. Codex speaks the third
one — OpenAI Responses — where the transcript is ``input`` (a list of typed
items) and the system prompt is ``instructions``. That body reached the
endpoint and was rejected outright: ``Missing required field: messages``.

The tempting fix is to translate Responses into chat messages, compress, and
translate back. It is the wrong fix, and this module deliberately does not do
it. A Responses transcript carries fields that are opaque to us and that the
provider requires back byte-for-byte — ``reasoning.encrypted_content`` above
all, plus ``call_id`` pairing and Codex's own
``internal_chat_message_metadata_passthrough``. A translation round trip is
lossy by construction, and the loss is silent: the request still looks valid
and the provider rejects it, or worse, accepts it with the model's reasoning
chain quietly severed. ``_responses_input_to_waste_messages`` in the OpenAI
handler carries the same warning for the same reason — it is telemetry-only,
"never used as a compression input".

So this module builds a *view*, not a translation:

* Every compressible text slot in the body becomes one chat-shaped pseudo
  message. One slot, one message — never joined, so putting the text back
  never has to guess how to split it again.
* Every item that is not a text slot — ``reasoning`` above all — produces no
  message at all. It is not shown to the compressor, cannot be rewritten by
  it, and survives in the outgoing body exactly as it arrived.
* A call item's input (``custom_tool_call.input``, ``function_call.arguments``)
  *is* a text slot: 9.2% of transcript bytes across 51 real Codex sessions,
  and resent on every turn like everything else. ``arguments`` is a JSON
  document the provider parses, so it carries one extra condition on the way
  back (``_json_safe``).
* Putting it back is by position: view message *i* owns slot *i*. The slots
  are rebuilt from the original ``input`` rather than carried along, because
  ``build_view`` is a pure function of the body — recomputing is cheaper than
  threading state through the turn and cannot go stale.

If the pipeline ever hands back a list that does not line up with the slots,
``apply_view`` returns the body unchanged rather than guessing. Compression is
an optimisation; a mangled transcript is a broken request.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

#: ``*_call_output`` items: a tool's result coming back into the transcript.
#: This is where nearly all the compressible bulk in an agent session lives.
OUTPUT_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "function_call_output",
        "custom_tool_call_output",
        "local_shell_call_output",
        "apply_patch_call_output",
    }
)

#: Call items, and the field carrying what the model passed to the tool.
#: Measured over 51 real Codex sessions these are 9.2% of transcript bytes --
#: worth taking, but they are not tool *output* and the two differ in kind:
#: output is data the tool produced, while this is what the model said. It is
#: still resent on every turn, and ``custom_tool_call.input`` in particular
#: carries whole scripts and patches.
#:
#: ``function_call.arguments`` is a JSON string the provider parses, so it is
#: guarded separately on the way back (see ``_json_safe``); it is also only
#: 0.3% of bytes, and real ones have been seen carrying encrypted payloads,
#: so very little is lost when the guard refuses.
CALL_INPUT_FIELDS: dict[str, str] = {
    "custom_tool_call": "input",
    "local_shell_call": "input",
    "apply_patch_call": "input",
    "function_call": "arguments",
}

#: Content part types that hold plain text we may rewrite. Responses uses
#: ``input_text`` on the way in and ``output_text`` on the way out; both appear
#: in a resent transcript.
TEXT_PART_TYPES: frozenset[str] = frozenset({"input_text", "output_text", "text"})


#: Where a piece of text lived, so it can be put back.
#: ``kind`` is one of:
#:   ``instructions``  — the top-level ``instructions`` string
#:   ``content``       — ``input[i]["content"][j]["text"]``
#:   ``content_str``   — ``input[i]["content"]`` held a bare string
#:   ``output``        — ``input[i]["output"][j]["text"]``
#:   ``output_str``    — ``input[i]["output"]`` held a bare string
#:   ``input_str``     — the whole ``input`` was a bare string
#:   ``call``          — ``input[i][<the item's call-input field>]``
@dataclass(frozen=True)
class Slot:
    kind: str
    item: int = -1
    part: int = -1
    field: str = ""


@dataclass
class ResponsesView:
    """A chat-shaped read of a Responses body, plus how to undo it."""

    messages: list[dict[str, Any]]
    slots: list[Slot]

    def __len__(self) -> int:
        return len(self.slots)


def is_responses_body(body: Any) -> bool:
    """True for a Responses-shaped request body.

    ``input`` is the discriminator and ``messages`` is the veto: a body
    carrying both is a chat body that happens to have an ``input`` field, and
    the chat path already knows what to do with it.
    """
    if not isinstance(body, dict):
        return False
    return "input" in body and "messages" not in body


#: Set on the body when a view is attached, so rebuilding the provider body
#: knows to fold it back rather than having to re-derive the wire shape. It is
#: a Headroom control key and is stripped like the rest of them, so it never
#: reaches a provider.
#:
#: Sniffing for ``input`` instead looks equivalent and is not: by then the view
#: is sitting under ``messages``, so the arrival-time predicate cannot be
#: reused, and a chat body that merely happens to carry an ``input`` field
#: would be mistaken for a Responses turn and have its ``messages`` dropped.
#: The marker says what actually happened rather than inferring it.
VIEW_MARKER = "_headroom_responses_view"


def mark_view(body: dict[str, Any]) -> None:
    body[VIEW_MARKER] = True


def carries_view(body: Any) -> bool:
    """True when :func:`mark_view` attached a view to this body."""
    return isinstance(body, dict) and body.get(VIEW_MARKER) is True


#: Where :func:`lift_additional_tools` keeps the plan that puts Codex's tool
#: carriers back. A Headroom control key: stripped before a provider sees it.
TOOLS_PLAN_KEY = "_headroom_additional_tools_plan"


def lift_additional_tools(body: dict[str, Any]) -> int:
    """Move Codex's ``additional_tools`` input items into top-level ``tools``.

    Codex >= 0.149 sends its tool definitions as ``input`` items (25 KB, about
    40% of a Codex request) and no top-level ``tools``. Every tools consumer on
    the gateway turn -- schema compaction, the tool-search hooks, tools token
    accounting -- reads ``tools``, so on this path none of them saw a Codex
    tool. The proxy path has lifted them since #3185; this is the same lift.
    The carriers hold no text slot, so the view is the same either way.
    :func:`restore_additional_tools` puts them back before the body leaves.
    Returns the number of definitions lifted.
    """
    from headroom.proxy.handlers.openai import _lift_codex_additional_tools

    plan: list[dict[str, Any]] = []
    lifted = _lift_codex_additional_tools(body, restore_plan=plan)
    if lifted:
        body[TOOLS_PLAN_KEY] = plan
    return lifted


def restore_additional_tools(out: dict[str, Any], plan: Any) -> None:
    """Write top-level ``tools`` back into the carriers *plan* recorded.

    The provider must get the shape Codex sent: a stateful Codex session that
    gets its tools as a request parameter instead of transcript items loses
    them after the first turn (#3186).
    """
    from headroom.proxy.handlers.openai import _restore_codex_additional_tools

    if isinstance(plan, list) and plan:
        _restore_codex_additional_tools(out, plan)


def set_responses_tools(body: dict[str, Any], tools: Any) -> None:
    """Set *tools* on a Responses provider body, inside its carriers when
    the client sent them that way (a re-drive's reloaded tools)."""
    plan: list[dict[str, Any]] = []
    if not body.get("tools"):
        from headroom.proxy.handlers.openai import _lift_codex_additional_tools

        _lift_codex_additional_tools(body, restore_plan=plan)
    if plan or not has_tool_carriers(body):
        body["tools"] = tools
        restore_additional_tools(body, plan)
        return
    # The lift is switched off (HEADROOM_CODEX_ADDITIONAL_TOOLS_LIFT=0), so the
    # carriers were never lifted and *tools* holds only what a hook added:
    # append those to the first carrier rather than send both shapes at once.
    items = list(body["input"])
    first = next(i for i, item in enumerate(items) if _is_carrier(item))
    carrier = dict(items[first])
    names = {t.get("name") for t in carrier["tools"] if isinstance(t, dict)}
    added = [t for t in tools or [] if not (isinstance(t, dict) and t.get("name") in names)]
    carrier["tools"] = [*carrier["tools"], *added]
    items[first] = carrier
    body["input"] = items


def _is_carrier(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and item.get("type") == "additional_tools"
        and isinstance(item.get("tools"), list)
    )


def has_tool_carriers(body: dict[str, Any]) -> bool:
    """Does this Responses body declare tools in ``additional_tools`` items?"""
    items = body.get("input")
    return isinstance(items, list) and any(_is_carrier(item) for item in items)


def _part_text(part: Any) -> str | None:
    if not isinstance(part, dict):
        return None
    if part.get("type") not in TEXT_PART_TYPES:
        return None
    text = part.get("text")
    return text if isinstance(text, str) else None


def build_view(body: dict[str, Any]) -> ResponsesView:
    """A chat-shaped view of every text slot in *body*, in document order.

    Pure: the same body always yields the same slots, which is what lets
    ``apply_view`` rebuild them instead of being handed them.
    """
    messages: list[dict[str, Any]] = []
    slots: list[Slot] = []

    def emit(role: str, text: str, slot: Slot, *, tool_call_id: str | None = None) -> None:
        message: dict[str, Any] = {"role": role, "content": text}
        if tool_call_id:
            # The pipeline keys tool results off this; without it a fold that
            # groups by call would treat every result as the same call.
            message["tool_call_id"] = tool_call_id
        messages.append(message)
        slots.append(slot)

    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        emit("system", instructions, Slot("instructions"))

    data = body.get("input")
    if isinstance(data, str):
        if data:
            emit("user", data, Slot("input_str"))
        return ResponsesView(messages, slots)
    if not isinstance(data, list):
        return ResponsesView(messages, slots)

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        kind = item.get("type")

        if kind in OUTPUT_ITEM_TYPES:
            call_id = item.get("call_id")
            call_id = call_id if isinstance(call_id, str) else None
            output = item.get("output")
            if isinstance(output, str):
                if output:
                    emit("tool", output, Slot("output_str", index), tool_call_id=call_id)
            elif isinstance(output, list):
                for part_index, part in enumerate(output):
                    text = _part_text(part)
                    if text:
                        emit(
                            "tool",
                            text,
                            Slot("output", index, part_index),
                            tool_call_id=call_id,
                        )
            continue

        call_field = CALL_INPUT_FIELDS.get(kind or "")
        if call_field is not None:
            value = item.get(call_field)
            if kind == "local_shell_call" and isinstance(item.get("action"), dict):
                # Shown so its result can be classified. Never written back:
                # `_json_safe` refuses a field that is not a string.
                call_field, value = "action", json.dumps(item["action"])
            if isinstance(value, str) and value:
                call_id = item.get("call_id")
                emit(
                    "assistant",
                    value,
                    Slot("call", index, field=call_field),
                    tool_call_id=call_id if isinstance(call_id, str) else None,
                )
            continue

        # A `message` item. Anything else -- `reasoning` above all -- is opaque
        # on purpose and contributes no slot.
        if kind is not None and kind != "message":
            continue

        role = item.get("role")
        role = role if isinstance(role, str) and role else "user"
        content = item.get("content")
        if isinstance(content, str):
            if content:
                emit(role, content, Slot("content_str", index))
        elif isinstance(content, list):
            for part_index, part in enumerate(content):
                text = _part_text(part)
                if text:
                    emit(role, text, Slot("content", index, part_index))

    return ResponsesView(messages, slots)


def build_recall_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Chat messages for memory recall: one per Responses item, all its text.

    ``build_view`` emits one message per rewritable text slot so a compression
    change maps back to its place. Recall needs whole turns instead: a
    two-block user prompt must query with both blocks, and an assistant reply or
    tool result must count once against the lookback, not once per block.
    """
    view = build_view(body)
    messages: list[dict[str, Any]] = []
    last_item = -1
    for message, slot in zip(view.messages, view.slots, strict=True):
        if slot.item >= 0 and slot.item == last_item and messages[-1]["role"] == message["role"]:
            messages[-1]["content"] += "\n" + message["content"]
        else:
            messages.append(dict(message))
        last_item = slot.item
    return messages


def _json_safe(original: Any, replacement: str) -> bool:
    """May *replacement* stand in for *original* in a call-input field?

    ``function_call.arguments`` is a JSON document the provider parses to
    dispatch the call. A compressor works on text and has no reason to emit
    valid JSON, so shortening one would usually turn a working request into a
    parse error at the provider -- the exact failure this module exists to
    avoid. When the original parses as JSON the replacement must too, or the
    field keeps what it had.

    A field that was never JSON (``custom_tool_call.input`` holds shell
    commands and patches) has nothing to protect and passes straight through.
    """
    if not isinstance(original, str):
        return False
    try:
        json.loads(original)
    except (ValueError, TypeError):
        return True
    try:
        json.loads(replacement)
    except (ValueError, TypeError):
        return False
    return True


def message_text(message: Any) -> str | None:
    """The text the pipeline left in a view message.

    It may hand back a bare string or a content list, depending on which
    stage last touched it, so both are accepted.
    """
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [t for t in (_part_text(p) for p in content) if t is not None]
        if parts:
            return "\n".join(parts)
        return ""
    return None


def view_maps_back(body: dict[str, Any], messages: list[dict[str, Any]]) -> bool:
    """Do *messages* line up one-to-one with *body*'s text slots?"""
    return len(messages) == len(build_view(body).slots)


def continuation_items(messages: list[Any]) -> list[dict[str, Any]] | None:
    """Responses ``input`` items for messages a re-drive appended after the view.

    A provider item (it has a ``type``: ``function_call``, ``reasoning``, ...)
    goes back exactly as given, call ids and opaque fields included; a
    chat-shaped message becomes the equivalent items. ``None`` when one cannot
    be encoded, so the caller never forwards half a continuation.
    """
    items: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        if "type" in message:
            items.append(message)
            continue
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            text = message_text(message)
            if not isinstance(call_id, str) or text is None:
                return None
            items.append({"type": "function_call_output", "call_id": call_id, "output": text})
            continue
        if not isinstance(role, str) or not role:
            return None
        calls = message.get("tool_calls") or []
        text = message_text(message) if message.get("content") is not None else ""
        if text is None or (not text and not calls):
            return None
        if text:
            part = "output_text" if role == "assistant" else "input_text"
            items.append(
                {"type": "message", "role": role, "content": [{"type": part, "text": text}]}
            )
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or not isinstance(call.get("id"), str):
                return None
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": function.get("name"),
                    "arguments": function.get("arguments") or "",
                }
            )
    return items


def append_input(body: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    """A copy of *body* whose ``input`` ends with *items* (a bare string input
    becomes its user message first)."""
    data = body.get("input")
    if isinstance(data, str):
        data = (
            [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": data}]}]
            if data
            else []
        )
    elif not isinstance(data, list):
        data = []
    return {**body, "input": [*data, *items]}


def apply_view(
    body: dict[str, Any],
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    """Write the view's text back into a copy of *body*.

    Returns ``(body, applied)``. ``applied`` is False when no text changed,
    and also when the messages do not line up with the slots rebuilt from
    *body* (:func:`view_maps_back` tells the two apart), in which case the
    body comes back untouched: a transcript we cannot map confidently is one
    we must not rewrite.
    """
    view = build_view(body)
    if len(messages) != len(view.slots):
        return body, False

    out = copy.deepcopy(body)
    data = out.get("input")
    changed = False

    for message, slot in zip(messages, view.slots):
        text = message_text(message)
        if text is None:
            continue

        if slot.kind == "instructions":
            if out.get("instructions") != text:
                out["instructions"] = text
                changed = True
            continue

        if slot.kind == "input_str":
            if out.get("input") != text:
                out["input"] = text
                changed = True
            continue

        if not isinstance(data, list) or not (0 <= slot.item < len(data)):
            continue
        item = data[slot.item]
        if not isinstance(item, dict):
            continue

        if slot.kind == "call":
            if not _json_safe(item.get(slot.field), text):
                continue
            if item.get(slot.field) != text:
                item[slot.field] = text
                changed = True
            continue

        if slot.kind in ("content_str", "output_str"):
            field = "content" if slot.kind == "content_str" else "output"
            if item.get(field) != text:
                item[field] = text
                changed = True
            continue

        field = "content" if slot.kind == "content" else "output"
        parts = item.get(field)
        if not isinstance(parts, list) or not (0 <= slot.part < len(parts)):
            continue
        part = parts[slot.part]
        if isinstance(part, dict) and part.get("text") != text:
            part["text"] = text
            changed = True

    return out, changed
