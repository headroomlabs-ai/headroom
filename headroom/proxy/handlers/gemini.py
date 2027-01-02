"""Gemini handler mixin for HeadroomProxy.

Contains all Google Gemini API handlers including format conversion utilities.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote_plus

from headroom.ccr_files import bind_http_file_session

if TYPE_CHECKING:
    from fastapi import Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    from headroom.proxy.cost import CostTracker

from headroom.agent_savings import proxy_pipeline_kwargs
from headroom.cache.prefix_replay import (
    memo_tenant,
    prefix_replay_enabled,
    replay_apply,
)
from headroom.ccr import CCR_TOOL_NAME
from headroom.ccr.unredeemable import restore_unredeemable_markers, retrieval_tool_offered
from headroom.copilot_auth import build_copilot_upstream_url
from headroom.log_safety import safe_id
from headroom.proxy.auth_mode import classify_client
from headroom.proxy.compression_decision import CompressionDecision
from headroom.proxy.handlers._failure_logging import log_request_failure
from headroom.proxy.handlers.streaming import _gemini_requested_candidates
from headroom.proxy.helpers import (
    COMPRESSION_TIMEOUT_SECONDS,
    _headroom_bypass_enabled,
    extract_tags,
    invalid_request_body_message,
    project_key_strategy_from_config,
    sanitize_forwarded_response_headers,
)
from headroom.proxy.identity import resolve_memory_identity
from headroom.proxy.memory_scope import (
    InjectedMemory,
    capture_injected_memory,
    max_frozen_messages_for_injected_memory,
    message_token_counts_for_stripped_snapshot,
    resolve_memory_scope,
    strip_injected_memory_for_snapshot,
)
from headroom.proxy.modes import is_cache_mode
from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.rate_limit_identity import rate_limit_identity
from headroom.proxy.tenant_key import resolve_tenant_key
from headroom.proxy.token_counting import gemini_output_tokens
from headroom.proxy.upstream_watchdog import gateway_timeout_status

logger = logging.getLogger("headroom.proxy")

DEFAULT_CLOUDCODE_API_URL = "https://cloudcode-pa.googleapis.com"
ANTIGRAVITY_DAILY_API_URL = "https://daily-cloudcode-pa.sandbox.googleapis.com"


def _usage_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    return int(value)


def _gemini_allowed_function_names(request_body: dict[str, Any]) -> set[str] | None:
    """Names the model may call under the request's ``toolConfig``; ``None`` means any declared.

    Gemini keeps declarations while ``functionCallingConfig`` turns calling
    off (mode ``NONE``) or limits it to ``allowedFunctionNames``.
    """
    config = request_body.get("toolConfig") or request_body.get("tool_config")
    if not isinstance(config, dict):
        return None
    calling = config.get("functionCallingConfig") or config.get("function_calling_config")
    if not isinstance(calling, dict):
        return None
    if str(calling.get("mode", "")).upper() == "NONE":
        return set()
    allowed = calling.get("allowedFunctionNames") or calling.get("allowed_function_names")
    return {str(name) for name in allowed} if isinstance(allowed, list) else None


def _well_formed_tools(tools: Any) -> bool:
    """Whether a retrieval declaration can be added to Gemini ``tools``.

    A malformed list is forwarded as sent, for the provider to reject.
    """
    if tools is None:
        return True
    return isinstance(tools, list) and all(
        isinstance(tool, dict)
        and isinstance(declarations := tool.get("functionDeclarations", []), list)
        and all(isinstance(declaration, dict) for declaration in declarations)
        for tool in tools
    )


def _without_unredeemable_markers(
    optimized_messages: list[Any],
    messages: list[Any],
    request_body: dict[str, Any],
    *,
    tokenizer: Any,
    optimized_tokens: int,
    endpoint: str,
    request_id: str,
) -> tuple[list[Any], int]:
    """Messages with marker-carrying items restored when no retrieval tool is callable.

    ``request_body`` carries the request's native ``tools`` and ``toolConfig``.
    Returns the messages to forward and their token count.
    """
    allowed = _gemini_allowed_function_names(request_body)
    tools = request_body.get("tools")
    declarations = []
    for tool in tools if isinstance(tools, list) else ():
        if not isinstance(tool, dict):
            continue
        declared = tool.get("functionDeclarations") or tool.get("function_declarations")
        declarations += [
            declaration
            for declaration in (declared if isinstance(declared, list) else ())
            if isinstance(declaration, dict)
            and (allowed is None or declaration.get("name") in allowed)
        ]
    if retrieval_tool_offered(declarations):
        return optimized_messages, optimized_tokens
    restored = restore_unredeemable_markers(
        optimized_messages, messages, endpoint=endpoint, request_id=request_id
    )
    if restored is optimized_messages:
        return optimized_messages, optimized_tokens
    return restored, tokenizer.count_messages(restored)


class _GeminiContinuationError(Exception):
    def __init__(self, status_code: int, content: bytes, headers: dict[str, str]) -> None:
        super().__init__(f"Gemini continuation failed with HTTP {status_code}")
        self.status_code = status_code
        self.content = content
        self.headers = headers


class GeminiHandlerMixin:
    """Mixin providing Gemini API handler methods for HeadroomProxy."""

    cost_tracker: CostTracker | None = None

    async def _count_tokens_offloaded(self, model, messages):  # noqa: ANN001, ANN201
        from headroom.proxy.token_counting import count_tokens_offloaded

        return await count_tokens_offloaded(self, model, messages)

    @classmethod
    def _model_turn_breaks(cls, messages: list[dict], contents: list[Any]) -> frozenset[int]:
        """Message indexes where a model turn missing from ``messages`` ended a turn.

        ``messages`` holds only contents with text, so a model turn that is only
        a function call is not in it. It still ends the turn before it, which
        prefix replay needs to know (see ``headroom.cache.prefix_replay.tail_spans``).
        """
        breaks: set[int] = set()
        index = 1 if messages and messages[0].get("role") == "system" else 0
        for content in contents:
            if any(isinstance(p.get("text"), str) for p in cls._dict_parts(content)):
                index += 1
            elif isinstance(content, dict) and content.get("role") == "model":
                breaks.add(index)
        return frozenset(breaks)

    async def _gemini_apply_pipeline(
        self,
        request,  # noqa: ANN001
        headers: dict[str, str],
        messages: list[dict],
        contents: list[Any],
        *,
        model: str,
        tokenizer,  # noqa: ANN001
        context_limit: int,
        frozen_count: int,
        waste_messages: list[dict] | None = None,
    ):  # noqa: ANN202 - TransformResult
        """Run the compression pipeline on a Gemini view, off the event loop.

        ``tokenizer`` is the handler's ruler: the replay recount and the
        inflation guard compare against it (#5037). In replay mode
        (``HEADROOM_PREFIX_MODE=replay``) the frozen prefix is recomputed from
        the request instead of taken from the tracker.
        """
        from headroom.utils import extract_user_query

        kwargs = {
            "token_counter": tokenizer,
            "model_limit": context_limit,
            **proxy_pipeline_kwargs(self.config),
        }
        breaks = self._model_turn_breaks(messages, contents)
        if not prefix_replay_enabled():
            if waste_messages is not None:
                kwargs["waste_messages"] = waste_messages
            return await self._run_compression_in_executor(
                lambda: self.openai_pipeline.apply(
                    messages=messages,
                    model=model,
                    context=extract_user_query(messages),
                    frozen_message_count=frozen_count,
                    turn_breaks=breaks,
                    **kwargs,
                ),
                timeout=COMPRESSION_TIMEOUT_SECONDS,
            )
        # A key in the query string is the credential too.
        credential = {"x-goog-api-key": request.query_params.get("key", ""), **headers}
        tenant = memo_tenant(resolve_tenant_key(request)[0], credential)

        def run():  # noqa: ANN202 - TransformResult
            result = replay_apply(
                lambda msgs, frozen: self.openai_pipeline.apply(
                    messages=msgs,
                    model=model,
                    context=extract_user_query(msgs),
                    frozen_message_count=frozen,
                    turn_breaks=breaks,
                    **kwargs,
                ),
                messages,
                tenant=tenant,
                pipeline="gemini",
                model=model,
                kwargs=kwargs,
                breaks=breaks,
            )
            # The live tail's counts cover only that tail: count the whole
            # request here, still off the event loop.
            result.tokens_before = tokenizer.count_messages(messages)
            result.tokens_after = tokenizer.count_messages(result.messages)
            return result

        return await self._run_compression_in_executor(run, timeout=COMPRESSION_TIMEOUT_SECONDS)

    def _gemini_replay_forwarded_prefix(
        self,
        optimized_messages: list[dict],
        messages: list[dict],
        prefix_tracker,  # noqa: ANN001 - PrefixCacheTracker (avoid runtime import)
        frozen_count: int,
        tokenizer,  # noqa: ANN001
    ):
        """Replay the previously forwarded (compressed) prefix byte-identical (#3394).

        ``frozen_message_count`` only stops the pipeline from RECOMPRESSING the
        prefix; the freeze branch then forwards the client's ORIGINAL bytes -
        but Gemini's implicit cache holds the COMPRESSED form forwarded last
        turn, so raw originals would bust it. ``finalize_turn`` overlays the
        tracker's last-forwarded (compressed) bytes over the pipeline output.
        Self-guarded: no-op unless this turn provably extends the previous one
        (positional, append-only, non-inflating); a decline forwards the
        pipeline's own output.
        """
        from headroom.proxy.session_engine import finalize_turn

        return finalize_turn(
            optimized_messages,
            messages,
            prefix_tracker.get_last_original_messages(),
            prefix_tracker.get_last_forwarded_messages(),
            count_tokens=tokenizer.count_messages,
            confirmed_frozen_count=frozen_count,
        )

    async def _gemini_resolve_prefix_tracker(
        self, request, model, messages, partition: str | None = None
    ):  # noqa: ANN001, ANN202
        """Session tracker + freeze floor for this Gemini conversation (#3394).

        Mirrors the Anthropic/OpenAI handlers: the tracker is fed from the
        response's cache usage (buffered: ``update_from_response`` after the
        upstream reply; streaming: the ``prefix_tracker`` param of
        ``_stream_response``) so the next turn freezes the forwarded prefix.
        """
        session_id = self.session_tracker_store.compute_session_id(request, model, messages)
        await bind_http_file_session(self, request)
        tracker = self.session_tracker_store.resolve_tracker(
            session_id, "gemini", messages=messages, partition=partition
        )
        return tracker, tracker.get_frozen_message_count()

    @staticmethod
    def _gemini_conversation_key(tracker) -> str | None:  # noqa: ANN001
        """Lineage under which a Gemini turn's ``tokens_saved`` is a running total.

        The client re-sends the raw ``contents`` every turn, so the
        whole-transcript diff repeats every earlier removal; the outcome
        funnel differences it per lineage (#5069).
        """
        savings_key = getattr(tracker, "savings_key", None)
        return f"gemini:{savings_key}" if isinstance(savings_key, str) else None

    def _is_cloudcode_antigravity_request(
        self, body: dict[str, Any], headers: dict[str, str]
    ) -> bool:
        """Detect Pi/OpenClaw antigravity requests routed via Cloud Code Assist."""
        user_agent = headers.get("user-agent", "").lower()
        body_user_agent = str(body.get("userAgent", "")).lower()
        return (
            body.get("requestType") == "agent"
            or body_user_agent == "antigravity"
            or user_agent.startswith("antigravity/")
        )

    def _resolve_cloudcode_base_url(
        self, is_antigravity: bool, upstream_override: str | None = None
    ) -> str:
        """Resolve upstream base URL for Pi Cloud Code Assist / Antigravity traffic.

        ``upstream_override`` comes from the ``x-headroom-cloudcode-upstream``
        header that ``headroom wrap agy``'s local front sets to the host agy
        originally called (e.g. ``https://daily-cloudcode-pa.googleapis.com``).
        It is honored only for https Cloud Code Assist origins.
        """
        if upstream_override:
            from headroom.providers.antigravity.mitm import is_allowed_cloudcode_upstream

            if is_allowed_cloudcode_upstream(upstream_override):
                return upstream_override.rstrip("/")
            logger.warning("Ignoring non-Cloud-Code upstream override: %r", upstream_override)
        if is_antigravity:
            return ANTIGRAVITY_DAILY_API_URL
        return getattr(self, "CLOUDCODE_API_URL", DEFAULT_CLOUDCODE_API_URL).rstrip("/")

    @staticmethod
    def _dict_parts(content: Any) -> list[dict]:
        """Return the dict entries of a Gemini content's ``parts``.

        ``parts`` is request-controlled. ``.get("parts", [])`` only falls back
        when the key is absent, so a present-but-null ``parts`` returns ``None``
        (crashing ``for part in parts``), and a list carrying a bare string —
        which a client that treats ``parts`` as a string array can send —
        crashes ``part.get(...)`` / ``key in part`` semantics downstream.
        Coerce to a clean list of dict parts so every caller can iterate safely.
        """
        if not isinstance(content, dict):
            return []
        parts = content.get("parts")
        if not isinstance(parts, list):
            return []
        return [part for part in parts if isinstance(part, dict)]

    def _has_non_text_parts(self, content: dict) -> bool:
        """Check if a Gemini content entry has non-text parts.

        Non-text parts include:
        - inlineData: Base64-encoded images/media
        - fileData: File references (URI + MIME type)
        - functionCall: Function calls from model
        - functionResponse: Responses to function calls
        - executableCode / codeExecutionResult: Gemini code-execution parts,
          echoed back in contents[] on later turns
        - thought / thoughtSignature: thinking parts, which must round-trip intact
        - toolCall / toolResponse: server-side (built-in) tool parts, which the
          client echoes back in contents[] on later turns
        - non-string text, which the text round trip cannot rebuild
        - any part without a ``text`` field: the rebuild only carries text, so
          a part kind not listed here would otherwise be dropped silently

        The REST API accepts both the camelCase JSON names and the snake_case
        proto field names (``inline_data``, ``function_call``, ...), so both
        spellings are checked.

        Args:
            content: A single Gemini content entry with 'parts' list.

        Returns:
            True if any part contains non-text data.
        """
        for part in self._dict_parts(content):
            if not isinstance(part.get("text"), str) or any(
                key in part
                for key in (
                    "inlineData",
                    "fileData",
                    "functionCall",
                    "functionResponse",
                    "executableCode",
                    "codeExecutionResult",
                    "thought",
                    "thoughtSignature",
                    "toolCall",
                    "toolResponse",
                    "inline_data",
                    "file_data",
                    "function_call",
                    "function_response",
                    "executable_code",
                    "code_execution_result",
                    "thought_signature",
                    "tool_call",
                    "tool_response",
                )
            ):
                return True
        return False

    def _rebuild_gemini_contents(
        self,
        original_contents: list[dict],
        preserved_indices: set[int],
        preserved_contents: dict[int, dict],
        optimized_contents: list[dict],
    ) -> list[dict]:
        """Interleave preserved (non-text) entries back into optimized_contents at their
        original positions.

        preserved_indices uses original contents[] indices, but optimized_contents uses
        a different (shorter) index space because entries with no text parts were excluded
        from the messages[] sent for compression.  Using orig_idx directly to overwrite
        optimized_contents[orig_idx] corrupts or silently drops entries.

        This method walks original_contents in order, placing each position with either
        the preserved original (for non-text entries) or the next optimized text entry.
        """
        opt_iter = iter(optimized_contents)
        result: list[dict] = []
        for idx, content in enumerate(original_contents):
            had_text = any(isinstance(p.get("text"), str) for p in self._dict_parts(content))
            if idx in preserved_indices:
                result.append(preserved_contents[idx])
                if had_text:
                    # Entry also produced a message; consume but discard the optimized version
                    next(opt_iter, None)
            else:
                opt_entry = next(opt_iter, None)
                if opt_entry is not None:
                    result.append(opt_entry)
                # else: dropped by compression — omit
        return result

    @staticmethod
    def _carry_tail_append_into_preserved(
        original_contents: list[dict],
        preserved_indices: set[int],
        preserved_contents: dict[int, dict],
        before_messages: list[dict],
        after_messages: list[dict],
    ) -> bool:
        """Carry a memory tail append onto a preserved contents[] entry.

        ``_rebuild_gemini_contents`` forwards preserved (non-text) entries
        verbatim and discards their converted message, so text appended to
        that message never reaches the upstream body (#4419). Find the one
        message the tail append changed, map it to its contents[] index the
        same way the rebuild does (the k-th non-system message pairs with the
        k-th entry that has a text part), and, when that entry is preserved
        and is the latest user entry, append the same suffix to a copy of its
        last text part.

        Returns False when the append would be dropped: the target is a
        preserved entry older than the latest user entry. Writing memory into
        that older turn would change an already-cached prefix, so the caller
        skips the injection instead of logging one that never reaches the wire.
        """
        if len(before_messages) != len(after_messages):
            return True
        changed = [i for i, (b, a) in enumerate(zip(before_messages, after_messages)) if b is not a]
        if len(changed) != 1:
            return True
        msg_idx = changed[0]
        before = before_messages[msg_idx].get("content")
        after = after_messages[msg_idx].get("content")
        if not (isinstance(before, str) and isinstance(after, str)):
            return True
        if not after.startswith(before) or len(after) == len(before):
            return True
        suffix = after[len(before) :]

        ordinal = sum(1 for m in before_messages[:msg_idx] if m.get("role") != "system")
        text_entry_indices = [
            idx
            for idx, content in enumerate(original_contents)
            if any(isinstance(p.get("text"), str) for p in GeminiHandlerMixin._dict_parts(content))
        ]
        if ordinal >= len(text_entry_indices):
            return True
        content_idx = text_entry_indices[ordinal]
        if content_idx not in preserved_indices:
            return True
        latest_user_idx = max(
            (
                idx
                for idx, content in enumerate(original_contents)
                if (content.get("role", "user") if isinstance(content, dict) else "user") == "user"
            ),
            default=None,
        )
        if content_idx != latest_user_idx:
            return False

        entry = preserved_contents[content_idx]
        # Copy the raw list so every part (including non-dict ones) is kept as-is.
        parts = list(entry["parts"])
        last_text = max(
            i for i, p in enumerate(parts) if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
        parts[last_text] = {**parts[last_text], "text": parts[last_text]["text"] + suffix}
        preserved_contents[content_idx] = {**entry, "parts": parts}
        return True

    def _gemini_contents_to_messages(
        self,
        contents: list[dict],
        system_instruction: dict | None = None,
        *,
        include_function_responses: bool = False,
    ) -> tuple[list[dict], set[int]]:
        """Convert Gemini contents[] format to OpenAI messages[] format for optimization.

        Gemini format:
            contents: [{"role": "user", "parts": [{"text": "..."}]}]
            systemInstruction: {"parts": [{"text": "..."}]}

        OpenAI format:
            messages: [{"role": "user", "content": "..."}]

        When include_function_responses is True, functionResponse payloads are
        additionally emitted as ``role="tool"`` messages so waste-signal
        detection can see tool output (#819). That richer list is telemetry-only:
        entries with non-text parts stay in preserved_indices and are restored
        verbatim, so it must never be used as the compression input.

        Returns:
            Tuple of (messages, preserved_indices) where preserved_indices contains
            the indices of content entries that have non-text parts (images, function
            calls, etc.) and should not be compressed.
        """
        messages = []
        preserved_indices: set[int] = set()

        # Add system instruction as system message
        if system_instruction:
            sys_parts = self._dict_parts(system_instruction)
            text_parts = [p["text"] for p in sys_parts if isinstance(p.get("text"), str)]
            if text_parts:
                messages.append({"role": "system", "content": "\n".join(text_parts)})

        # Convert contents to messages
        for idx, content in enumerate(contents):
            # Track content entries with non-text parts
            if self._has_non_text_parts(content):
                preserved_indices.add(idx)

            role = content.get("role", "user") if isinstance(content, dict) else "user"
            # Map Gemini roles to OpenAI roles
            if role == "model":
                role = "assistant"

            parts = self._dict_parts(content)
            text_parts = [p["text"] for p in parts if isinstance(p.get("text"), str)]

            if text_parts:
                messages.append({"role": role, "content": "\n".join(text_parts)})

            if include_function_responses:
                for part in parts:
                    function_response = part.get("functionResponse", part.get("function_response"))
                    if function_response is None:
                        continue
                    payload = self._function_response_text(function_response)
                    if payload:
                        messages.append({"role": "tool", "content": payload})

        return messages, preserved_indices

    # functionResponse string fields shorter than this are left alone.
    _FUNCTION_RESPONSE_MIN_CHARS = 1500

    def _compress_function_responses(
        self,
        contents: list[Any],
        model: str,
        context_limit: int,
        query: str,
        tokenizer: Any,
    ) -> tuple[int, int, list[str], list[tuple[dict, str, str]]]:
        """Compress large string fields of functionResponse parts.

        Agent clients such as the Antigravity CLI send tool results (file
        reads, shell output, search hits) as ``functionResponse`` parts, which
        the text pipeline preserves verbatim, so on agent traffic it finds
        almost nothing to compress. This pass converts the conversation to
        OpenAI messages (``assistant`` tool calls + ``tool`` results, in order)
        so the pipeline's own tool-output policies apply (recent-code and
        recent-read protection, content routing). Only the compressed tool
        results are returned, as ``(response_dict, key, new_value)``
        replacements for the caller to apply; nothing is mutated here, so a
        timed-out run in the executor cannot change a request mid-flight.
        Every other part, including ``functionCall``/``thoughtSignature``,
        stays byte-identical.

        Returns ``(tokens_before, tokens_after, transforms, replacements)`` for
        the qualifying fields only; ``(0, 0, [], [])`` when nothing qualified.
        """
        messages: list[dict[str, Any]] = []
        targets: dict[str, tuple[dict, str]] = {}
        call_args: dict[str, dict] = {}
        counter = 0

        for content in contents:
            role = content.get("role", "user") if isinstance(content, dict) else "user"
            for part in self._dict_parts(content):
                text = part.get("text")
                if isinstance(text, str) and text and not part.get("thought"):
                    messages.append(
                        {"role": "assistant" if role == "model" else "user", "content": text}
                    )
                call = part.get("functionCall", part.get("function_call"))
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    args = call.get("args")
                    call_args[call["id"]] = args if isinstance(args, dict) else {}
                fr = part.get("functionResponse", part.get("function_response"))
                if not isinstance(fr, dict):
                    continue
                response = fr.get("response")
                if not isinstance(response, dict):
                    continue
                name = fr.get("name") if isinstance(fr.get("name"), str) else "tool"
                for key, value in response.items():
                    if not isinstance(value, str) or len(value) < self._FUNCTION_RESPONSE_MIN_CHARS:
                        continue
                    counter += 1
                    fr_id = fr.get("id") if isinstance(fr.get("id"), str) else None
                    tool_call_id = f"{fr_id or 'fr'}#{counter}"
                    messages.append(
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": tool_call_id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(
                                            call_args.get(fr_id or "", {}), default=str
                                        ),
                                    },
                                }
                            ],
                        }
                    )
                    messages.append(
                        {"role": "tool", "tool_call_id": tool_call_id, "content": value}
                    )
                    targets[tool_call_id] = (response, key)

        if not targets:
            return 0, 0, [], []

        result = self.openai_pipeline.apply(
            messages=messages,
            model=model,
            model_limit=context_limit,
            context=query,
            **proxy_pipeline_kwargs(self.config),
        )

        before = after = 0
        replacements: list[tuple[dict, str, str]] = []
        for msg in result.messages:
            if msg.get("role") != "tool":
                continue
            target = targets.get(msg.get("tool_call_id", ""))
            new_value = msg.get("content")
            if target is None or not isinstance(new_value, str):
                continue
            response, key = target
            old_value = response[key]
            old_tokens = tokenizer.count_text(old_value)
            new_tokens = tokenizer.count_text(new_value)
            before += old_tokens
            if new_value != old_value and new_tokens < old_tokens:
                replacements.append((response, key, new_value))
                after += new_tokens
            else:
                after += old_tokens
        transforms = list(result.transforms_applied) if replacements else []
        return before, after, transforms, replacements

    @staticmethod
    def _function_response_text(function_response: dict) -> str:
        """Serialize a functionResponse payload for waste-signal parsing."""
        response = function_response.get("response")
        if response is None:
            return ""
        if isinstance(response, str):
            return response
        try:
            return json.dumps(response, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(response)

    def _messages_to_gemini_contents(self, messages: list[dict]) -> tuple[list[dict], dict | None]:
        """Convert OpenAI messages[] format back to Gemini contents[] format.

        Returns:
            (contents, system_instruction) tuple
        """
        contents = []
        system_instruction = None

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                # Extract as systemInstruction
                system_instruction = {"parts": [{"text": content}]}
            else:
                # Map OpenAI roles to Gemini roles
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": content}]})

        return contents, system_instruction

    async def _enforce_request_rate_limit(
        self, request: Request, headers: dict[str, str], provider_name: str
    ) -> None:
        """Raise HTTP 429 when the caller is over the request rate limit.

        One identity rule for every provider
        (headroom/proxy/rate_limit_identity.py).
        """
        if not self.rate_limiter:
            return
        from fastapi import HTTPException

        allowed, wait_seconds = await self.rate_limiter.check_request(
            rate_limit_identity(request, headers)
        )
        if not allowed:
            await self.metrics.record_rate_limited(provider=provider_name, source="headroom")
            raise HTTPException(
                status_code=429,
                detail=f"Rate limited. Retry after {wait_seconds:.1f}s",
            )

    async def handle_gemini_generate_content(
        self,
        request: Request,
        model: str,
        upstream_base_url: str | None = None,
        provider_name: str = "gemini",
    ) -> Response | StreamingResponse:
        """Handle Gemini native /v1beta/models/{model}:generateContent endpoint.

        Gemini's native API differs from OpenAI:
        - Input: `contents[]` with `parts[]` instead of `messages`
        - System: `systemInstruction` instead of system message
        - Auth: `x-goog-api-key` header instead of `Authorization: Bearer`
        - Output: `candidates[].content.parts[].text`
        """
        from fastapi import HTTPException
        from fastapi.responses import JSONResponse, Response

        from headroom.proxy.helpers import (
            MAX_REQUEST_BODY_SIZE,
            RequestBodyTooLarge,
            read_request_json_with_bytes,
        )
        from headroom.proxy.request_limit_policy import COMPRESSION_BODY_MAX_BYTES

        def _stream_url(base_url: str) -> str:
            query_parts = []
            for part in request.url.query.split("&") if request.url.query else []:
                key = unquote_plus(part.split("=", 1)[0])
                if key != "alt":
                    query_parts.append(part)
            query_parts.append("alt=sse")
            return f"{base_url}?{'&'.join(query_parts)}"

        start_time = time.time()
        request_id = await self._next_request_id()

        # Check request body size
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_REQUEST_BODY_SIZE:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "message": f"Request body too large. Maximum size is {MAX_REQUEST_BODY_SIZE // (1024 * 1024)}MB",
                        "code": 413,
                    }
                },
            )

        # Parse request
        try:
            body, original_body_bytes = await read_request_json_with_bytes(request)
        except RequestBodyTooLarge:
            raise
        except (json.JSONDecodeError, ValueError) as e:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": invalid_request_body_message(e),
                        "code": 400,
                    }
                },
            )

        contents = body.get("contents", [])
        if not isinstance(contents, list):
            # Malformed contents: nothing to compress, so forward the body as-is
            contents = []
        from headroom.telemetry.session import record_images

        record_images(contents, request_id)

        headers = dict(request.headers.items())
        headers.pop("host", None)
        headers.pop("content-length", None)
        tags = extract_tags(headers)
        # Anthropic and OpenAI bind here; Gemini did not, so anything an ASGI
        # extension recorded into the request scope was dropped on the floor
        # for Gemini traffic only — silently, because an empty ledger and an
        # unbound one look identical at the outcome funnel.
        from headroom.proxy.savings_attribution import bind_scope

        bind_scope(tags, request.scope)
        client = classify_client(headers)
        # PR-A5 (P5-49): strip internal x-headroom-* from upstream-bound
        # headers AFTER `_extract_tags` reads them. Memory user-id reads
        # `request.headers` below.
        from headroom.proxy.helpers import _strip_internal_headers, log_outbound_headers

        _pre_strip_count_gem = sum(1 for k in headers if k.lower().startswith("x-headroom-"))
        headers = _strip_internal_headers(headers)
        log_outbound_headers(
            forwarder="gemini_generate_content",
            stripped_count=_pre_strip_count_gem,
            request_id=request_id,
        )
        await self._enforce_request_rate_limit(request, headers, provider_name)

        # Budget check
        cost_tracker = self.cost_tracker
        if cost_tracker:
            allowed, remaining = cost_tracker.check_budget()
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=cost_tracker.budget_denial_detail(),
                )
        if len(original_body_bytes) > COMPRESSION_BODY_MAX_BYTES:
            is_streaming = request.query_params.get("alt") == "sse" or request.url.path.endswith(
                ":streamGenerateContent"
            )
            passthrough_path = request.url.path
            if is_streaming:
                passthrough_path = passthrough_path.replace(
                    ":generateContent", ":streamGenerateContent"
                )
            passthrough_base = upstream_base_url or self.GEMINI_API_URL
            passthrough_url = build_copilot_upstream_url(
                passthrough_base, passthrough_path, openai_compatible=False
            )
            if is_streaming:
                passthrough_url = _stream_url(passthrough_url)
            elif request.url.query:
                passthrough_url = f"{passthrough_url}?{request.url.query}"
            headers.pop("content-encoding", None)
            headers.pop("transfer-encoding", None)
            assert self.http_client is not None, "http_client must be initialized"
            upstream_request = self.http_client.build_request(
                request.method, passthrough_url, headers=headers, content=original_body_bytes
            )
            logger.info(
                "[%s] event=compression_passthrough reason=request_body_soft_limit "
                "bytes=%d threshold=%d",
                request_id,
                len(original_body_bytes),
                COMPRESSION_BODY_MAX_BYTES,
            )
            return await self.handle_passthrough(
                request,
                passthrough_base,
                endpoint_name="streamGenerateContent" if is_streaming else "generateContent",
                provider=provider_name,
                _upstream_request=upstream_request,
                _model=model,
                _start_time=start_time,
            )

        # Memory: Get user ID when memory is enabled. Reads `request.headers`
        # directly because `headers` was stripped of `x-headroom-*` (PR-A5).
        memory_user_id: str | None = None
        memory_request_ctx = None
        if self.memory_handler:
            memory_user_id = resolve_memory_identity(request)
            # Per-project memory routing (GH #462). Gemini's
            # ``systemInstruction`` field carries the system prompt;
            # ``extract_system_prompt`` doesn't know that shape, so we
            # pull it directly when present and fall back to the
            # request body for OpenAI/Anthropic-shaped payloads.
            from headroom.memory.storage_router import (
                RequestContext as _MemRequestContext,
            )
            from headroom.memory.storage_router import (
                extract_system_prompt as _extract_sys_prompt,
            )

            gemini_sys = body.get("systemInstruction") or body.get("system_instruction") or {}
            sys_text = ""
            if isinstance(gemini_sys, dict):
                parts = gemini_sys.get("parts") or []
                if isinstance(parts, list):
                    for p in parts:
                        if isinstance(p, dict):
                            t = p.get("text")
                            if isinstance(t, str):
                                sys_text += ("\n" if sys_text else "") + t
            if not sys_text:
                sys_text = _extract_sys_prompt(body)

            memory_request_ctx = _MemRequestContext(
                headers=dict(request.headers),
                system_prompt=sys_text,
                base_user_id=memory_user_id,
                project_root_override=(
                    getattr(self.memory_handler.config, "project_root_override", "") or None
                ),
                key_strategy=project_key_strategy_from_config(getattr(self, "config", None)),
            )

        # Canonical memory-injection gate (parallels Anthropic + OpenAI).
        # Pre-PR-this Gemini's memory site silently ignored
        # `x-headroom-bypass: true`, mutating request bytes under the
        # user's "don't touch my bytes" signal.
        from headroom.proxy.helpers import get_memory_injection_mode, log_memory_injection
        from headroom.proxy.memory_decision import MemoryDecision
        from headroom.proxy.memory_query import MemoryQuery

        memory_decision = MemoryDecision.decide(
            headers=request.headers,
            memory_handler=self.memory_handler,
            memory_user_id=memory_user_id,
            mode_name=get_memory_injection_mode(),
        )
        memory_decision.apply_to_tags(tags)
        memory_scope, tracker_partition = resolve_memory_scope(
            decision=memory_decision,
            memory_handler=self.memory_handler,
            user_id=memory_user_id,
            request_context=memory_request_ctx,
            mode=getattr(getattr(self, "config", None), "mode", None),
        )

        # Convert Gemini format to messages for optimization
        system_instruction = body.get("systemInstruction")
        messages, preserved_indices = self._gemini_contents_to_messages(
            contents, system_instruction
        )

        # Store original content entries that have non-text parts before compression
        preserved_contents = {idx: contents[idx] for idx in preserved_indices}

        # Early exit if ALL content has non-text parts (nothing to compress)
        if len(preserved_indices) == len(contents):
            # All content has non-text parts, skip compression entirely
            # Just forward the request as-is
            query_params = dict(request.query_params)
            is_streaming = query_params.get("alt") == "sse" or request.url.path.endswith(
                ":streamGenerateContent"
            )
            if upstream_base_url:
                url = build_copilot_upstream_url(
                    upstream_base_url, request.url.path, openai_compatible=False
                )
                if is_streaming:
                    url = url.replace(":generateContent", ":streamGenerateContent")
                if request.url.query:
                    url = f"{url}?{request.url.query}"
            else:
                url = f"{self.GEMINI_API_URL}/v1beta/models/{model}:generateContent"
            if "key" in query_params and not upstream_base_url:
                url += f"?key={query_params['key']}"

            if is_streaming:
                if upstream_base_url:
                    stream_url = _stream_url(url.split("?", 1)[0])
                else:
                    stream_url = _stream_url(
                        f"{self.GEMINI_API_URL}/v1beta/models/{model}:streamGenerateContent"
                    )
                return await self._stream_response(
                    stream_url,
                    headers,
                    body,
                    "gemini",
                    model,
                    request_id,
                    0,
                    0,
                    0,
                    [],
                    tags,
                    0,
                    outcome_provider=provider_name,
                )
            else:
                response = await self._retry_request("POST", url, headers, body)
                total_latency = (time.time() - start_time) * 1000
                total_input_tokens = 0
                output_tokens = 0
                cache_read_tokens = 0
                try:
                    resp_json = response.json()
                    usage = resp_json.get("usageMetadata", {})
                    # Gemini omits or nulls these counts on some responses
                    # (e.g. a safety-blocked turn with no candidates). A
                    # present-null leaves .get returning None, and the max(0,
                    # prompt - cache_read) below (and RequestOutcome's int
                    # output_tokens) would then raise TypeError on the non-error
                    # path. Mirrors the streaming _usage_int guard.
                    total_input_tokens = _usage_int(usage.get("promptTokenCount"))
                    output_tokens = gemini_output_tokens(
                        usage
                    )  # includes thinking tokens (2.5-family)
                    cache_read_tokens = _usage_int(usage.get("cachedContentTokenCount"))
                except (json.JSONDecodeError, ValueError, KeyError, TypeError, AttributeError):
                    pass
                await self._record_request_outcome(
                    RequestOutcome(
                        request_id=request_id,
                        provider=provider_name,
                        model=model,
                        status_code=response.status_code,
                        original_tokens=total_input_tokens,
                        optimized_tokens=total_input_tokens,
                        # Gemini's own promptTokenCount (inclusive of cached content).
                        provider_input_tokens=total_input_tokens,
                        output_tokens=output_tokens,
                        tokens_saved=0,
                        attempted_input_tokens=total_input_tokens,
                        cache_read_tokens=cache_read_tokens,
                        uncached_input_tokens=max(0, total_input_tokens - cache_read_tokens),
                        total_latency_ms=total_latency,
                        num_messages=len(contents),
                        tags=tags or {},
                        client=client,
                    )
                )
                response_headers = sanitize_forwarded_response_headers(response.headers)
                response_headers["x-headroom-tokens-before"] = str(total_input_tokens)
                response_headers["x-headroom-tokens-after"] = str(total_input_tokens)
                response_headers["x-headroom-tokens-saved"] = "0"
                response_headers["x-headroom-model"] = model
                if cache_read_tokens > 0:
                    response_headers["x-headroom-cached"] = "true"
                return Response(
                    content=response.content,
                    status_code=response.status_code,
                    headers=response_headers,
                )

        # Prefix freeze floor + compressed-prefix replay (#3394).
        gemini_prefix_tracker, gemini_frozen_count = await self._gemini_resolve_prefix_tracker(
            request, model, messages, partition=tracker_partition
        )

        # Token counting (offloaded off the event loop — GH #1701)
        tokenizer, original_tokens = await self._count_tokens_offloaded(model, messages)

        if self.rate_limiter:
            allowed, wait_seconds = await self.rate_limiter.check_tokens(
                rate_limit_identity(request, headers), original_tokens
            )
            if not allowed:
                await self.metrics.record_rate_limited(provider=provider_name)
                raise HTTPException(
                    status_code=429,
                    detail=f"Token rate limited. Retry after {wait_seconds:.1f}s",
                )

        # Optimization
        transforms_applied: list[str] = []
        waste_signals_dict: dict[str, int] | None = None
        optimized_messages = messages
        optimized_tokens = original_tokens

        _compression_failed = False
        _decision = CompressionDecision.decide(
            headers=request.headers,
            config=self.config,
            usage_reporter=self.usage_reporter,
            messages=messages,
        )
        _decision.apply_to_tags(tags)
        if not _decision.should_compress:
            logger.info(
                f"[{request_id}] Compression skipped: reason={_decision.passthrough_reason}"
            )
        if _decision.should_compress:
            try:
                # Use OpenAI pipeline (similar message format)
                context_limit = self.openai_provider.get_context_limit(model)
                # Richer conversion incl. functionResponse payloads so tool
                # output reaches waste-signal detection (#819); telemetry-only.
                waste_messages, _ = self._gemini_contents_to_messages(
                    contents, system_instruction, include_function_responses=True
                )
                result = await self._gemini_apply_pipeline(
                    request,
                    headers,
                    messages,
                    contents,
                    model=model,
                    tokenizer=tokenizer,
                    context_limit=context_limit,
                    frozen_count=gemini_frozen_count,
                    waste_messages=waste_messages,
                )
                if result.messages != messages:
                    optimized_messages = result.messages
                    transforms_applied = result.transforms_applied
                    # Use pipeline's token counts for consistency with pipeline logs
                    original_tokens = result.tokens_before
                    optimized_tokens = result.tokens_after
                if result.waste_signals:
                    waste_signals_dict = result.waste_signals.to_dict()
            except Exception as e:
                _compression_failed = True
                logger.warning(f"[{request_id}] Gemini optimization failed: {e}")

        # Guard: if "optimization" inflated tokens, revert to originals. Not in
        # replay mode: earlier turns are recomputed compressed every turn.
        if optimized_tokens > original_tokens and not prefix_replay_enabled():
            logger.warning(
                f"[{request_id}] Optimization inflated tokens "
                f"({original_tokens} -> {optimized_tokens}), reverting to original messages"
            )
            optimized_messages = messages
            optimized_tokens = original_tokens
            transforms_applied = []

        if _decision.should_compress:
            # Replay last turn's compressed prefix over this turn's output so
            # the frozen region goes out byte-identical (#3394). Gated on the
            # compression decision: a bypassed request's bytes stay untouched.
            _final = self._gemini_replay_forwarded_prefix(
                optimized_messages,
                messages,
                gemini_prefix_tracker,
                gemini_frozen_count,
                tokenizer,
            )
            optimized_messages = _final.messages
            if _final.tokens is not None:
                optimized_tokens = _final.tokens

        query_params = dict(request.query_params)
        is_streaming = query_params.get("alt") == "sse" or request.url.path.endswith(
            ":streamGenerateContent"
        )
        # A marker no callable retrieval tool can redeem goes out as the client sent it.
        if not self._gemini_adds_callable_retrieval(body, is_streaming=is_streaming):
            optimized_messages, optimized_tokens = _without_unredeemable_markers(
                optimized_messages,
                messages,
                body,
                tokenizer=tokenizer,
                optimized_tokens=optimized_tokens,
                endpoint="generateContent",
                request_id=request_id,
            )
        tokens_saved = original_tokens - optimized_tokens
        # None on a bypassed turn: its 0 is not the running total. A failed
        # compression still replays the frozen prefix, so its diff is.
        conversation_key = self._gemini_conversation_key(gemini_prefix_tracker)
        conversation_tokens_saved = max(0, tokens_saved) if _decision.should_compress else None
        optimization_latency = (time.time() - start_time) * 1000

        # Memory: inject context for Gemini requests.
        #
        # PR-B6: memory context auto-injects to the live-zone tail (the
        # latest user message) — never to the system / systemInstruction
        # field. The cache hot zone is sacrosanct (invariant I2). When
        # the memory handler is in ``MemoryMode.TOOL`` its
        # ``search_and_format_context`` returns ``None`` so nothing flows
        # in here.
        memory_injected_text: InjectedMemory | str | None = None
        if memory_decision.inject:
            # Memory-handler is guaranteed present when inject=True.
            # Add a timeout wrapping (matches Anthropic + Responses) so
            # a slow memory backend can't stall Gemini requests — pre-
            # PR-this Gemini was the only handler without one.
            #
            # The append uses provider="openai" because Gemini reuses
            # OpenAI's user-message content shape after the proxy's
            # gemini-contents → messages → gemini-contents round-trip.
            # That's a real coupling, not a bug — `_append_to_latest_
            # user_tail` only knows two surface shapes; openai matches
            # the post-conversion structure exactly.
            try:
                if self.memory_handler.config.inject_context and is_cache_mode(
                    getattr(getattr(self, "config", None), "mode", None)
                ):
                    # Cache mode never injects context, so the next-turn prefix
                    # bytes stay byte-equal to this turn's bytes. Skip the search
                    # too: its result could only be discarded.
                    from headroom.utils import extract_user_query

                    log_memory_injection(
                        request_id=request_id,
                        session_id=None,
                        decision="skipped_cache_mode",
                        bytes_injected=0,
                        query=extract_user_query(optimized_messages) or "",
                        tags=tags,
                    )
                elif self.memory_handler.config.inject_context:
                    memory_context = await asyncio.wait_for(
                        self.memory_handler.search_and_format_context(
                            memory_user_id,
                            optimized_messages,
                            request_context=memory_request_ctx,
                            query=MemoryQuery.from_messages(optimized_messages),
                        ),
                        timeout=(self.config.anthropic_pre_upstream_memory_context_timeout_seconds),
                    )
                    if memory_context:
                        previous_messages = optimized_messages
                        new_messages, bytes_appended = (
                            self.memory_handler._append_to_latest_user_tail(
                                previous_messages,
                                memory_context,
                                provider="openai",
                            )
                        )
                        # Entries with non-text parts are restored verbatim by
                        # _rebuild_gemini_contents; carry the append onto them so
                        # it is not dropped after being logged, or skip it.
                        if bytes_appended > 0 and not self._carry_tail_append_into_preserved(
                            contents,
                            preserved_indices,
                            preserved_contents,
                            previous_messages,
                            new_messages,
                        ):
                            bytes_appended = 0
                        if bytes_appended > 0:
                            optimized_messages = new_messages
                            memory_injected_text = capture_injected_memory(
                                previous_messages, new_messages, memory_context
                            )
                            logger.info(
                                f"[{request_id}] Memory: Injected {bytes_appended} chars "
                                f"into latest user message tail for user {memory_user_id} (gemini)"
                            )
                            log_memory_injection(
                                request_id=request_id,
                                session_id=None,
                                decision="injected_live_zone_tail_gemini",
                                bytes_injected=bytes_appended,
                                query=None,
                                tags=tags,
                            )
                        else:
                            logger.debug(
                                f"[{request_id}] Memory: no eligible user message; "
                                "skipped tail injection (gemini)"
                            )
            except Exception as e:
                logger.warning(f"[{request_id}] Memory injection failed (gemini): {e}")

        native_tools = body.get("tools")
        native_function_declarations = None

        def rebuild_tools(function_declarations: list[dict]) -> list[dict]:
            rebuilt_tools = []
            replaced = False
            declaration_tools = [
                tool for tool in body.get("tools") or [] if "functionDeclarations" in tool
            ]
            later_names = {
                declaration.get("name")
                for tool in declaration_tools[1:]
                for declaration in tool["functionDeclarations"]
            }
            first_declarations = [
                declaration
                for declaration in function_declarations
                if declaration.get("name") not in later_names
            ]
            for tool in body.get("tools") or []:
                if "functionDeclarations" in tool and not replaced:
                    rebuilt_tools.append({**tool, "functionDeclarations": first_declarations})
                    replaced = True
                else:
                    rebuilt_tools.append(tool)
            if not replaced:
                rebuilt_tools.append({"functionDeclarations": function_declarations})
            return rebuilt_tools

        ccr_inject_system_instructions = getattr(
            self.config, "ccr_inject_system_instructions", False
        )
        retrieval_tool_injected = False
        # Keyed on the markers in the outgoing body, not on this turn's savings:
        # a replayed prefix still carries markers the model may retrieve, and
        # the tool must then be declared on every such turn.
        if not _headroom_bypass_enabled(request.headers) and self._gemini_can_answer_retrieval(
            body, is_streaming=is_streaming
        ):
            from headroom.ccr import CCRToolInjector

            seen_names = set()
            native_function_declarations = []
            for tool in native_tools or []:
                for declaration in tool.get("functionDeclarations", []):
                    name = declaration.get("name")
                    if name not in seen_names:
                        native_function_declarations.append(declaration)
                        seen_names.add(name)
            injector = CCRToolInjector(
                provider="google",
                inject_tool=True,
                inject_system_instructions=ccr_inject_system_instructions,
            )
            from headroom.ccr.history_index import HistoryIndex

            # Off the event loop: verifying a marker the store misses indexes
            # the whole request's history.
            optimized_messages, injected_funcs, was_injected = await asyncio.to_thread(
                injector.process_request,
                optimized_messages,
                native_function_declarations,
                history=HistoryIndex(messages),
            )
            if was_injected:
                retrieval_tool_injected = True
                native_function_declarations = injected_funcs
                body["tools"] = rebuild_tools(injected_funcs)
            elif native_function_declarations is not None:
                native_function_declarations = list(native_function_declarations)

        # Convert back to Gemini format if optimized
        if optimized_messages != messages:
            optimized_contents, optimized_system = self._messages_to_gemini_contents(
                optimized_messages
            )
            optimized_contents = self._rebuild_gemini_contents(
                contents, preserved_indices, preserved_contents, optimized_contents
            )
            body["contents"] = optimized_contents
            if optimized_system:
                body["systemInstruction"] = optimized_system
            elif "systemInstruction" in body:
                del body["systemInstruction"]

        # Build URL - model is extracted from path. Vertex publisher
        # routes use the request's full path under the Vertex base URL;
        # native Gemini uses the public Gemini API shape.
        if upstream_base_url:
            url = build_copilot_upstream_url(
                upstream_base_url, request.url.path, openai_compatible=False
            )
            if is_streaming:
                url = url.replace(":generateContent", ":streamGenerateContent")
            if request.url.query:
                url = f"{url}?{request.url.query}"
        else:
            url = f"{self.GEMINI_API_URL}/v1beta/models/{model}:generateContent"

        # Preserve API key in query params if present
        if "key" in query_params and not upstream_base_url:
            url += f"?key={query_params['key']}"

        try:
            if is_streaming:
                # For streaming, use streamGenerateContent endpoint
                if upstream_base_url:
                    stream_url = _stream_url(url.split("?", 1)[0])
                else:
                    stream_url = _stream_url(
                        f"{self.GEMINI_API_URL}/v1beta/models/{model}:streamGenerateContent"
                    )

                return await self._stream_response(
                    stream_url,
                    headers,
                    body,
                    "gemini",
                    model,
                    request_id,
                    original_tokens,
                    optimized_tokens,
                    tokens_saved,
                    transforms_applied,
                    tags,
                    optimization_latency,
                    outcome_provider=provider_name,
                    prefix_tracker=gemini_prefix_tracker,
                    injected_memory_text=memory_injected_text,
                    original_messages=messages,
                    conversation_key=conversation_key,
                    conversation_tokens_saved=conversation_tokens_saved,
                    serve_ccr_retrieval=retrieval_tool_injected,
                )
            else:
                response = await self._retry_request("POST", url, headers, body)
                total_latency = (time.time() - start_time) * 1000

                total_input_tokens = optimized_tokens  # fallback
                # Gemini's own promptTokenCount, only when it reported one; the
                # fallback above is Headroom's estimate and must not pass as billed.
                provider_prompt_tokens = 0
                output_tokens = 0
                cache_read_tokens = 0
                resp_json = None
                response_content = response.content
                try:
                    resp_json = response.json()
                    usage = resp_json.get("usageMetadata", {})
                    # Gemini omits or nulls these counts on some responses
                    # (e.g. a safety-blocked turn with no candidates). A
                    # present-null leaves .get returning None, and the max(0,
                    # prompt - cache_read) below (plus RequestOutcome's int
                    # output_tokens) would then raise TypeError on the non-error
                    # path. Mirrors the streaming _usage_int guard.
                    total_input_tokens = int(
                        optimized_tokens
                        if usage.get("promptTokenCount") is None
                        else usage["promptTokenCount"]
                    )
                    if usage.get("promptTokenCount") is not None:
                        provider_prompt_tokens = total_input_tokens
                    output_tokens = gemini_output_tokens(
                        usage
                    )  # includes thinking tokens (2.5-family)
                    # Gemini returns cachedContentTokenCount for context-cached tokens
                    # These are charged at 10-25% of the input price depending on model
                    cache_read_tokens = _usage_int(usage.get("cachedContentTokenCount"))
                except (json.JSONDecodeError, ValueError, KeyError, TypeError, AttributeError) as e:
                    # A non-JSON upstream body (HTML/empty error page from an
                    # overloaded Google/Vertex frontend) makes response.json()
                    # raise JSONDecodeError (a ValueError). Without those in the
                    # tuple it escaped to the outer `except Exception` and became
                    # a synthetic 502, discarding the real upstream status/body
                    # and defeating client retry/backoff. Match the all-non-text
                    # sibling branch above, which falls through to forward the
                    # real status/content verbatim.
                    logger.debug(
                        f"[{request_id}] Failed to extract cached tokens from Gemini response: {e}"
                    )

                if (
                    response.status_code == 200
                    and isinstance(resp_json, dict)
                    and self.ccr_response_handler
                    and getattr(getattr(self.ccr_response_handler, "config", None), "enabled", True)
                    and self.ccr_response_handler.has_ccr_tool_calls(resp_json, "google")
                ):

                    async def api_call_fn(
                        native_contents: list[dict],
                        function_declarations: list[dict] | None,
                    ) -> dict[str, Any]:
                        continuation_body = {**body, "contents": native_contents}
                        if function_declarations is not None:
                            continuation_body["tools"] = rebuild_tools(function_declarations)
                        continuation_headers = {
                            key: value
                            for key, value in headers.items()
                            if key.lower()
                            not in ("accept-encoding", "content-encoding", "content-length")
                        }
                        continuation = await self._retry_request(
                            "POST", url, continuation_headers, continuation_body
                        )
                        if continuation.status_code >= 400:
                            return {
                                "_headroom_continuation_error": {
                                    "status_code": continuation.status_code,
                                    "content": continuation.content,
                                    "headers": dict(continuation.headers),
                                }
                            }
                        try:
                            return continuation.json()
                        except (json.JSONDecodeError, ValueError, TypeError):
                            return {
                                "_headroom_continuation_error": {
                                    "status_code": continuation.status_code,
                                    "content": continuation.content,
                                    "headers": dict(continuation.headers),
                                }
                            }

                    final_resp_json = await self.ccr_response_handler.handle_response(
                        resp_json,
                        body.get("contents", []),
                        native_function_declarations,
                        api_call_fn,
                        provider="google",
                        # The normalized messages hold each content's text parts
                        # newline-joined, as compressed; the raw body holds the rest.
                        history=[messages, json.loads(original_body_bytes)],
                    )
                    continuation_error = final_resp_json.get("_headroom_continuation_error")
                    if isinstance(continuation_error, dict):
                        raise _GeminiContinuationError(
                            continuation_error["status_code"],
                            continuation_error["content"],
                            continuation_error["headers"],
                        )
                    from headroom.ccr.response_handler import RESIDUAL_CCR_ERROR

                    if (
                        self.ccr_response_handler.residual_ccr_status(final_resp_json, "google")
                        == RESIDUAL_CCR_ERROR
                    ):
                        raise RuntimeError("Gemini CCR continuation left an unresolved retrieval")
                    resp_json = final_resp_json
                    response_content = json.dumps(resp_json).encode()
                    usage = resp_json.get("usageMetadata", {})
                    # A CCR continuation response can carry a present-null count
                    # (e.g. a safety-blocked continuation turn), where
                    # ``.get(key, prior)`` returns None rather than the prior
                    # value, and the ``max(0, prompt - cache_read)`` /
                    # ``total_input_tokens > 0`` arithmetic below would then raise
                    # TypeError and the outer handler would mask a successful 200
                    # as a synthetic 502. Guard with ``_usage_int`` (keeping the
                    # pre-continuation count as the fallback), mirroring the two
                    # sibling extraction sites above.
                    total_input_tokens = _usage_int(
                        usage.get("promptTokenCount"), total_input_tokens
                    )
                    if usage.get("promptTokenCount") is not None:
                        provider_prompt_tokens = total_input_tokens
                    if (
                        usage.get("candidatesTokenCount") is not None
                        or usage.get("thoughtsTokenCount") is not None
                    ):
                        output_tokens = gemini_output_tokens(
                            usage
                        )  # includes thinking tokens (2.5-family)
                    cache_read_tokens = _usage_int(
                        usage.get("cachedContentTokenCount"), cache_read_tokens
                    )

                uncached_input_tokens = max(0, total_input_tokens - cache_read_tokens)

                # Feed the prefix tracker (#3394). Gemini reports cache reads
                # only (cachedContentTokenCount); implicit caching exposes no
                # write counter, so the uncached input portion is the write
                # proxy - the same inference the OpenAI path makes. Only a
                # clean 200 with a parsed body feeds the tracker: nothing was
                # cached for an error or an unparseable response.
                if response.status_code == 200 and isinstance(resp_json, dict):
                    stripped_messages = strip_injected_memory_for_snapshot(
                        optimized_messages, memory_injected_text
                    )
                    if stripped_messages is not None:
                        message_token_counts = message_token_counts_for_stripped_snapshot(
                            gemini_prefix_tracker, optimized_messages, memory_injected_text
                        )
                        gemini_prefix_tracker.update_from_response(
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=max(total_input_tokens - cache_read_tokens, 0),
                            messages=stripped_messages,
                            message_token_counts=message_token_counts,
                            original_messages=messages,
                            max_frozen_messages=max_frozen_messages_for_injected_memory(
                                memory_injected_text
                            ),
                        )

                # optimized_tokens carries Gemini's own promptTokenCount, which is
                # on the provider's tokenizer scale (it feeds billing/dashboard),
                # while original_tokens is a LOCAL estimator count. When Gemini
                # counts the forwarded prompt higher than our estimator does,
                # attempted_input_tokens (optimized + saved) exceeded the local
                # original_tokens and shipped a structurally-impossible
                # eligible_pct > 100 plus a phantom tokens_inflated. Lift the
                # baseline onto the provider scale when a provider count is
                # present, mirroring the streaming finalizer's tested handling in
                # _finalize_stream_response so the two Gemini paths agree. Guarded
                # on a present count so a null/absent promptTokenCount leaves the
                # local baseline untouched.
                effective_original_tokens = (
                    max(original_tokens, total_input_tokens + tokens_saved)
                    if total_input_tokens > 0
                    else original_tokens
                )

                # Eligible-tracking is TODO for Gemini; pass the full
                # pre-compression request size as the fallback denominator.
                # This makes Gemini's contribution to the aggregate
                # active_savings_percent equal its whole-request ratio —
                # not ideal but coherent until per-part live-zone
                # tracking exists for this provider.
                #
                # Gemini reports read-side context-cache only via
                # ``cachedContentTokenCount``. There is no write counter
                # in the Gemini response; cache writes happen out-of-band
                # via the explicit Cache API. cache_write_* fields on the
                # outcome stay at their 0 defaults — the dataclass
                # handles "this provider doesn't have this concept"
                # without per-handler conditionals.
                outcome = RequestOutcome(
                    request_id=request_id,
                    provider=provider_name,
                    model=model,
                    status_code=response.status_code,
                    original_tokens=effective_original_tokens,
                    optimized_tokens=total_input_tokens,
                    # Gemini's own promptTokenCount (inclusive of cached content).
                    provider_input_tokens=provider_prompt_tokens,
                    output_tokens=output_tokens,
                    tokens_saved=tokens_saved,
                    conversation_key=conversation_key,
                    conversation_tokens_saved=conversation_tokens_saved,
                    attempted_input_tokens=total_input_tokens + tokens_saved,
                    cache_read_tokens=cache_read_tokens,
                    uncached_input_tokens=uncached_input_tokens,
                    total_latency_ms=total_latency,
                    overhead_ms=optimization_latency,
                    waste_signals=waste_signals_dict,
                    transforms_applied=tuple(transforms_applied),
                    num_messages=len(body.get("contents", [])),
                    tags=tags or {},
                    client=client,
                )
                await self._record_request_outcome(outcome)

                if tokens_saved > 0:
                    logger.info(
                        f"[{request_id}] Gemini {safe_id(model)}: {original_tokens:,} → {optimized_tokens:,} "
                        f"(saved {tokens_saved:,} tokens)"
                    )
                else:
                    logger.info(
                        f"[{request_id}] Gemini {safe_id(model)}: {original_tokens:,} tokens"
                    )

                # Remove transport framing headers (the body is re-framed here)
                # and inject Headroom compression metrics (for SaaS metering).
                response_headers = sanitize_forwarded_response_headers(response.headers)
                response_headers["x-headroom-tokens-before"] = str(original_tokens)
                response_headers["x-headroom-tokens-after"] = str(optimized_tokens)
                response_headers["x-headroom-tokens-saved"] = str(tokens_saved)
                response_headers["x-headroom-model"] = model
                if transforms_applied:
                    from headroom.proxy.cost import header_safe_transforms

                    response_headers["x-headroom-transforms"] = ",".join(
                        header_safe_transforms(transforms_applied)
                    )
                if cache_read_tokens > 0:
                    response_headers["x-headroom-cached"] = "true"
                if _compression_failed:
                    response_headers["x-headroom-compression-failed"] = "true"

                return Response(
                    content=response_content,
                    status_code=response.status_code,
                    headers=response_headers,
                )
        except _GeminiContinuationError as e:
            await self.metrics.record_failed(provider=provider_name)
            response_headers = sanitize_forwarded_response_headers(e.headers)
            return Response(content=e.content, status_code=e.status_code, headers=response_headers)
        except Exception as e:
            await self.metrics.record_failed(provider=provider_name)
            log_request_failure(
                request_id, "Gemini request", e, provider=provider_name, model=model
            )
            status_code = gateway_timeout_status(e, 502)
            return JSONResponse(
                status_code=status_code,
                content={
                    "error": {
                        "message": "An error occurred while processing your request. Please try again.",
                        "code": status_code,
                    }
                },
            )

    async def handle_google_cloudcode_stream(
        self,
        request: Request,
    ) -> StreamingResponse | JSONResponse:
        """Handle Pi/OpenClaw Google Cloud Code Assist and Antigravity streaming requests."""
        from fastapi import HTTPException
        from fastapi.responses import JSONResponse

        from headroom.proxy.helpers import _read_request_json

        start_time = time.time()
        request_id = await self._next_request_id()

        try:
            body = await _read_request_json(request)
        except (json.JSONDecodeError, ValueError) as e:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": invalid_request_body_message(e),
                        "code": 400,
                    }
                },
            )

        request_payload = body.get("request")
        if not isinstance(request_payload, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "Invalid Cloud Code Assist request: missing request payload",
                        "code": 400,
                    }
                },
            )

        model = body.get("model", "unknown")
        contents = request_payload.get("contents", [])
        from headroom.telemetry.session import record_images

        record_images(contents, request_id)
        headers = dict(request.headers.items())
        headers.pop("host", None)
        headers.pop("content-length", None)
        headers.pop("accept-encoding", None)
        tags = extract_tags(headers)
        from headroom.proxy.savings_attribution import bind_scope

        bind_scope(tags, request.scope)
        # Note: streaming handlers delegate to _stream_response, which
        # does its own classify_client. No need to compute here.
        is_antigravity = self._is_cloudcode_antigravity_request(body, headers)
        cloudcode_upstream_override = headers.get("x-headroom-cloudcode-upstream")
        # PR-A5 (P5-49): strip internal x-headroom-* from upstream-bound headers
        # AFTER `_extract_tags` and `is_cloudcode_antigravity` reads.
        from headroom.proxy.helpers import _strip_internal_headers, log_outbound_headers

        _pre_strip_count_cca = sum(1 for k in headers if k.lower().startswith("x-headroom-"))
        headers = _strip_internal_headers(headers)
        log_outbound_headers(
            forwarder="gemini_cloudcode_assist",
            stripped_count=_pre_strip_count_cca,
            request_id=request_id,
        )

        await self._enforce_request_rate_limit(request, headers, "gemini")

        # Budget check
        cost_tracker = self.cost_tracker
        if cost_tracker:
            allowed, remaining = cost_tracker.check_budget()
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail=cost_tracker.budget_denial_detail(),
                )

        system_instruction = request_payload.get("systemInstruction")
        optimization_system_instruction = None if is_antigravity else system_instruction
        messages, preserved_indices = self._gemini_contents_to_messages(
            contents if isinstance(contents, list) else [], optimization_system_instruction
        )
        preserved_contents = {
            idx: contents[idx]
            for idx in preserved_indices
            if isinstance(contents, list) and idx < len(contents)
        }

        # Prefix freeze floor + compressed-prefix replay (#3394).
        gemini_prefix_tracker, gemini_frozen_count = await self._gemini_resolve_prefix_tracker(
            request, model, messages
        )

        # Token counting (offloaded off the event loop — GH #1701)
        tokenizer, original_tokens = await self._count_tokens_offloaded(model, messages)
        if not messages:
            original_tokens = 0
        optimized_messages = messages
        optimized_tokens = original_tokens
        transforms_applied: list[str] = []

        _decision = CompressionDecision.decide(
            headers=request.headers,
            config=self.config,
            usage_reporter=self.usage_reporter,
            messages=messages,
        )
        _decision.apply_to_tags(tags)
        if not _decision.should_compress:
            logger.info(
                f"[{request_id}] Compression skipped: reason={_decision.passthrough_reason}"
            )
        fr_tokens_before = fr_tokens_after = 0
        fr_transforms: list[str] = []
        if _decision.should_compress and isinstance(contents, list):
            # Tool results (functionResponse) carry most of an agent's context
            # and the text pipeline below preserves them verbatim; compress them
            # in place first. Fails open: any error leaves them untouched.
            try:
                fr_context_limit = self.openai_provider.get_context_limit(model)
                fr_query = extract_user_query(messages)
                (
                    fr_tokens_before,
                    fr_tokens_after,
                    fr_transforms,
                    fr_replacements,
                ) = await self._run_compression_in_executor(
                    lambda: self._compress_function_responses(
                        contents, model, fr_context_limit, fr_query, tokenizer
                    ),
                    timeout=COMPRESSION_TIMEOUT_SECONDS,
                )
                for fr_response, fr_key, fr_value in fr_replacements:
                    fr_response[fr_key] = fr_value
                if fr_tokens_before:
                    logger.info(
                        f"[{request_id}] Cloud Code functionResponse compression: "
                        f"{fr_tokens_before} -> {fr_tokens_after} tokens"
                    )
            except Exception as e:
                fr_tokens_before = fr_tokens_after = 0
                fr_transforms = []
                logger.warning(f"[{request_id}] functionResponse compression failed: {e}")
        if _decision.should_compress:
            try:
                context_limit = self.openai_provider.get_context_limit(model)
                # Richer conversion incl. functionResponse payloads so tool
                # output reaches waste-signal detection (#819); telemetry-only.
                waste_messages, _ = self._gemini_contents_to_messages(
                    contents, system_instruction, include_function_responses=True
                )
                result = await self._gemini_apply_pipeline(
                    request,
                    headers,
                    messages,
                    contents,
                    model=model,
                    tokenizer=tokenizer,
                    context_limit=context_limit,
                    frozen_count=gemini_frozen_count,
                    waste_messages=waste_messages,
                )
                if result.messages != messages:
                    optimized_messages = result.messages
                    transforms_applied = result.transforms_applied
                    original_tokens = result.tokens_before
                    optimized_tokens = result.tokens_after
            except Exception as e:
                logger.warning(f"[{request_id}] Cloud Code Assist optimization failed: {e}")

        if optimized_tokens > original_tokens and not prefix_replay_enabled():
            logger.warning(
                f"[{request_id}] Cloud Code Assist optimization inflated tokens "
                f"({original_tokens} -> {optimized_tokens}), reverting to original messages"
            )
            optimized_messages = messages
            optimized_tokens = original_tokens
            transforms_applied = []

        # Replay BEFORE the contents/systemInstruction conversion below: the
        # payload is rebuilt from the replayed messages, so the frozen prefix
        # goes upstream byte-identical (#3394 review).
        if _decision.should_compress:
            # Replay last turn's compressed prefix over this turn's output so
            # the frozen region goes out byte-identical (#3394). Gated on the
            # compression decision: a bypassed request's bytes stay untouched.
            _final = self._gemini_replay_forwarded_prefix(
                optimized_messages,
                messages,
                gemini_prefix_tracker,
                gemini_frozen_count,
                tokenizer,
            )
            optimized_messages = _final.messages
            if _final.tokens is not None:
                optimized_tokens = _final.tokens

        # Cloud Code requests never get headroom_retrieve added.
        optimized_messages, optimized_tokens = _without_unredeemable_markers(
            optimized_messages,
            messages,
            request_payload,
            tokenizer=tokenizer,
            optimized_tokens=optimized_tokens,
            endpoint="streamGenerateContent (Cloud Code)",
            request_id=request_id,
        )
        if optimized_messages != messages:
            optimized_contents, optimized_system = self._messages_to_gemini_contents(
                optimized_messages
            )
            optimized_contents = self._rebuild_gemini_contents(
                contents if isinstance(contents, list) else [],
                preserved_indices,
                preserved_contents,
                optimized_contents,
            )
            request_payload["contents"] = optimized_contents
            if not is_antigravity:
                if optimized_system:
                    request_payload["systemInstruction"] = optimized_system
                elif "systemInstruction" in request_payload:
                    del request_payload["systemInstruction"]

        if fr_tokens_before:
            # functionResponse fields are outside ``messages``; add their
            # before/after so savings and the dashboard reflect them.
            original_tokens += fr_tokens_before
            optimized_tokens += fr_tokens_after
            transforms_applied = [*transforms_applied, *fr_transforms]

        tokens_saved = original_tokens - optimized_tokens
        optimization_latency = (time.time() - start_time) * 1000
        base_url = self._resolve_cloudcode_base_url(is_antigravity, cloudcode_upstream_override)
        stream_url = f"{base_url}/v1internal:streamGenerateContent"
        if request.url.query:
            stream_url = f"{stream_url}?{request.url.query}"

        return await self._stream_response(
            stream_url,
            headers,
            body,
            "gemini",
            model,
            request_id,
            original_tokens,
            optimized_tokens,
            tokens_saved,
            transforms_applied,
            tags,
            optimization_latency,
            prefix_tracker=gemini_prefix_tracker,
            original_messages=messages,
            conversation_key=self._gemini_conversation_key(gemini_prefix_tracker),
            # None on a bypassed turn: its 0 is not the running total.
            conversation_tokens_saved=(max(0, tokens_saved) if _decision.should_compress else None),
        )

    async def handle_gemini_stream_generate_content(
        self,
        request: Request,
        model: str,
        upstream_base_url: str | None = None,
    ) -> Response | StreamingResponse | JSONResponse:
        """Handle Gemini streaming endpoint /v1beta/models/{model}:streamGenerateContent."""
        return await self.handle_gemini_generate_content(
            request,
            model,
            upstream_base_url=upstream_base_url,
        )

    def _gemini_can_answer_retrieval(self, body: dict[str, Any], *, is_streaming: bool) -> bool:
        """Whether generateContent offers ``headroom_retrieve`` and answers the calls.

        A streaming call is withheld from the client and answered in a
        continuation round, which extends a single answer: a stream of several
        candidates, or with no retrieval rounds allowed, cannot be served.
        """
        handler = getattr(self, "ccr_response_handler", None)
        config = getattr(handler, "config", None)
        return bool(
            getattr(self.config, "ccr_inject_tool", True)
            and handler is not None
            and getattr(config, "enabled", True)
            and _well_formed_tools(body.get("tools"))
            and (
                not is_streaming
                or (
                    _gemini_requested_candidates(body) == 1
                    and getattr(config, "max_retrieval_rounds", 0) > 0
                )
            )
        )

    def _gemini_adds_callable_retrieval(self, body: dict[str, Any], *, is_streaming: bool) -> bool:
        """Whether generateContent adds a ``headroom_retrieve`` that ``toolConfig`` lets the model call."""
        allowed = _gemini_allowed_function_names(body)
        return self._gemini_can_answer_retrieval(body, is_streaming=is_streaming) and (
            allowed is None or CCR_TOOL_NAME in allowed
        )

    async def handle_gemini_count_tokens(
        self,
        request: Request,
        model: str,
        upstream_base_url: str | None = None,
        provider_name: str = "gemini",
    ) -> Response:
        """Handle Gemini /v1beta/models/{model}:countTokens endpoint with compression.

        This endpoint counts tokens AFTER applying compression, so users can see
        how many tokens they'll actually use after optimization.

        The request format is the same as generateContent:
            {"contents": [...], "systemInstruction": {...}}
        """
        from fastapi.responses import JSONResponse, Response

        from headroom.proxy.helpers import _read_request_json

        start_time = time.time()
        request_id = await self._next_request_id()

        # Parse request
        try:
            body = await _read_request_json(request)
        except (json.JSONDecodeError, ValueError) as e:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": invalid_request_body_message(e),
                        "code": 400,
                    }
                },
            )

        contents = body.get("contents", [])

        headers = dict(request.headers.items())
        headers.pop("host", None)
        headers.pop("content-length", None)
        client = classify_client(headers)
        tags = extract_tags(headers)
        # PR-A5 (P5-49): strip internal x-headroom-* before forwarding upstream.
        from headroom.proxy.helpers import _strip_internal_headers, log_outbound_headers

        _pre_strip_count_gem_count = sum(1 for k in headers if k.lower().startswith("x-headroom-"))
        headers = _strip_internal_headers(headers)
        log_outbound_headers(
            forwarder="gemini_count_tokens",
            stripped_count=_pre_strip_count_gem_count,
            request_id=request_id,
        )

        await self._enforce_request_rate_limit(request, headers, provider_name)

        # Convert Gemini format to messages for optimization
        system_instruction = body.get("systemInstruction")
        messages, preserved_indices = self._gemini_contents_to_messages(
            contents, system_instruction
        )

        # Store original content entries that have non-text parts before compression
        preserved_contents = {idx: contents[idx] for idx in preserved_indices}

        # Early exit if ALL content has non-text parts (nothing to compress)
        if len(preserved_indices) == len(contents):
            # All content has non-text parts, skip compression entirely
            # Just forward the countTokens request as-is
            if upstream_base_url:
                url = build_copilot_upstream_url(
                    upstream_base_url, request.url.path, openai_compatible=False
                )
                if request.url.query:
                    url = f"{url}?{request.url.query}"
            else:
                url = f"{self.GEMINI_API_URL}/v1beta/models/{model}:countTokens"
            query_params = dict(request.query_params)
            if "key" in query_params and not upstream_base_url:
                url += f"?key={query_params['key']}"

            response = await self._retry_request("POST", url, headers, body)
            response_headers = sanitize_forwarded_response_headers(response.headers)
            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=response_headers,
            )

        # Prefix freeze floor + compressed-prefix replay (#3394). Read-only:
        # countTokens feeds the shared session's freeze floor into the pipeline
        # but has no usage to feed back into the tracker.
        gemini_prefix_tracker, gemini_frozen_count = await self._gemini_resolve_prefix_tracker(
            request, model, messages
        )

        # Token counting (original, offloaded off the event loop — GH #1701)
        tokenizer, original_tokens = await self._count_tokens_offloaded(model, messages)

        # Apply compression using the same pipeline as generateContent
        transforms_applied: list[str] = []
        optimized_messages = messages

        # countTokens is the one Gemini handler that didn't pull tags
        # out of headers; sibling handlers do and thread them into the
        # outcome. Extract here so apply_to_tags below has a dict to
        # mutate and the outcome at end-of-call inherits the tag.
        tags = extract_tags(request.headers)
        from headroom.proxy.savings_attribution import bind_scope

        bind_scope(tags, request.scope)
        _decision = CompressionDecision.decide(
            headers=request.headers,
            config=self.config,
            usage_reporter=self.usage_reporter,
            messages=messages,
        )
        _decision.apply_to_tags(tags)
        if not _decision.should_compress:
            logger.info(
                f"[{request_id}] Compression skipped: reason={_decision.passthrough_reason}"
            )
        if _decision.should_compress:
            try:
                context_limit = self.openai_provider.get_context_limit(model)
                result = await self._gemini_apply_pipeline(
                    request,
                    headers,
                    messages,
                    contents,
                    model=model,
                    tokenizer=tokenizer,
                    context_limit=context_limit,
                    frozen_count=gemini_frozen_count,
                )
                if result.messages != messages:
                    optimized_messages = result.messages
                    transforms_applied = result.transforms_applied
            except Exception as e:
                logger.warning(f"[{request_id}] Gemini countTokens optimization failed: {e}")

        if _decision.should_compress:
            # Same compressed-prefix replay as generateContent (#3394), so the
            # count previews what the real call would forward.
            optimized_messages = self._gemini_replay_forwarded_prefix(
                optimized_messages,
                messages,
                gemini_prefix_tracker,
                gemini_frozen_count,
                tokenizer,
            ).messages
            # countTokens cannot see whether the generateContent that follows
            # streams, so it previews the buffered call: the cut stays only
            # when that call would add a retrieval tool the model may call.
            if not self._gemini_adds_callable_retrieval(body, is_streaming=False):
                optimized_messages, _ = _without_unredeemable_markers(
                    optimized_messages,
                    messages,
                    body,
                    tokenizer=tokenizer,
                    optimized_tokens=0,
                    endpoint="countTokens",
                    request_id=request_id,
                )

        # Convert back to Gemini format for the API call
        if optimized_messages != messages:
            optimized_contents, optimized_system = self._messages_to_gemini_contents(
                optimized_messages
            )
            optimized_contents = self._rebuild_gemini_contents(
                contents, preserved_indices, preserved_contents, optimized_contents
            )
            body["contents"] = optimized_contents
            if optimized_system:
                body["systemInstruction"] = optimized_system
            elif "systemInstruction" in body:
                del body["systemInstruction"]

        # Build URL
        if upstream_base_url:
            url = build_copilot_upstream_url(
                upstream_base_url, request.url.path, openai_compatible=False
            )
            if request.url.query:
                url = f"{url}?{request.url.query}"
        else:
            url = f"{self.GEMINI_API_URL}/v1beta/models/{model}:countTokens"

        # Preserve API key in query params if present
        query_params = dict(request.query_params)
        if "key" in query_params and not upstream_base_url:
            url += f"?key={query_params['key']}"

        try:
            response = await self._retry_request("POST", url, headers, body)
            total_latency = (time.time() - start_time) * 1000

            # Parse response to get token count
            compressed_tokens = 0
            try:
                resp_json = response.json()
                compressed_tokens = resp_json.get("totalTokens", 0)
            except (json.JSONDecodeError, ValueError) as e:
                logger.debug(f"[{request_id}] Failed to parse Gemini token count response: {e}")

            # Track stats
            tokens_saved = (
                max(0, original_tokens - compressed_tokens) if compressed_tokens > 0 else 0
            )

            # countTokens is a sizing helper: the provider generates and bills
            # nothing for it, so a successful call is logged below but never
            # booked as a request or as savings. An upstream rejection (429,
            # 5xx) still goes through the funnel, which records it under the
            # rate-limit / failure counters and stops before any success stats.
            if response.status_code >= 400:
                await self._record_request_outcome(
                    RequestOutcome(
                        request_id=request_id,
                        provider=provider_name,
                        model=model,
                        status_code=response.status_code,
                        original_tokens=original_tokens,
                        optimized_tokens=compressed_tokens,
                        output_tokens=0,
                        tokens_saved=tokens_saved,
                        attempted_input_tokens=compressed_tokens + tokens_saved,
                        total_latency_ms=total_latency,
                        transforms_applied=tuple(transforms_applied),
                        tags=tags,
                        client=client,
                    )
                )

            if tokens_saved > 0:
                logger.info(
                    f"[{request_id}] Gemini countTokens {safe_id(model)}: {original_tokens:,} → {compressed_tokens:,} "
                    f"(saved {tokens_saved:,} tokens, transforms: {transforms_applied})"
                )
            else:
                logger.info(
                    f"[{request_id}] Gemini countTokens {safe_id(model)}: {compressed_tokens:,} tokens"
                )

            # Remove transport framing headers (the body is re-framed here).
            response_headers = sanitize_forwarded_response_headers(response.headers)

            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=response_headers,
            )
        except Exception as e:
            await self.metrics.record_failed(provider=provider_name)
            log_request_failure(
                request_id, "Gemini countTokens", e, provider=provider_name, model=model
            )
            status_code = gateway_timeout_status(e, 502)
            return JSONResponse(
                status_code=status_code,
                content={
                    "error": {
                        "message": "An error occurred while processing your request. Please try again.",
                        "code": status_code,
                    }
                },
            )
