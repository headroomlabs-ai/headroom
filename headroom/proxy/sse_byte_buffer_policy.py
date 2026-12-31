"""Pure SSE byte-buffer parsing policy."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# SSE byte-buffer helper supports LF, CR and CRLF event separators (#4252).
# WHATWG SSE allows CR-only line endings; without b"\r\r" a CR-only stream
# never frames, so its tail stays buffered and memory_save never intercepts.
SSE_EVENT_TERMINATORS = (b"\n\n", b"\r\n\r\n", b"\r\r")
SSE_TERMINATOR_MAX_LEN = max(len(terminator) for terminator in SSE_EVENT_TERMINATORS)
# Bytes re-examined on the next incremental scan so a separator split across
# reads is still found.
SSE_SCAN_OVERLAP = SSE_TERMINATOR_MAX_LEN - 1
# Event cap used by telemetry/usage consumers (same budget as
# helpers.MAX_SSE_BUFFER_SIZE). Closed-response reconstruction calls the
# parser without a cap so legitimate large events are preserved.
MAX_SSE_EVENT_SIZE = 10 * 1024 * 1024
SSE_EVENT_LINE_PREFIX = "event:"
SSE_DATA_LINE_PREFIX = "data:"


def _field_value(line: str, prefix: str) -> str:
    """Value after ``prefix``; per the SSE spec only one leading space is removed."""
    value = line[len(prefix) :]
    return value[1:] if value.startswith(" ") else value


def find_sse_event_terminator(buf: bytearray, start: int = 0) -> tuple[int, int] | None:
    """Return the earliest complete SSE event terminator at or after ``start``."""
    if start < 0:
        start = 0
    matches = [
        (idx, len(terminator))
        for terminator in SSE_EVENT_TERMINATORS
        if (idx := buf.find(terminator, start)) != -1
    ]
    if not matches:
        return None
    return min(matches, key=lambda match: match[0])


def append_bounded_sse_bytes(buf: bytearray, chunk: bytes, max_bytes: int) -> bool:
    """Append ``chunk`` to ``buf`` without letting it grow past ``max_bytes``.

    Returns ``False`` while the buffer still fits. On overflow returns
    ``True`` and leaves ``buf`` holding a bounded prefix and suffix totaling
    exactly ``max_bytes``: the prefix gets the first ``max_bytes // 2``
    bytes and the suffix gets the remaining ``max_bytes - max_bytes // 2``
    bytes (the larger half for odd caps), taken from the newest bytes. The
    caller stops extending it after the ``True`` result.
    """
    if max_bytes <= 0:
        buf.clear()
        return True
    if len(buf) + len(chunk) <= max_bytes:
        buf.extend(chunk)
        return False
    half = max_bytes // 2
    tail_budget = max_bytes - half
    old = bytes(buf)
    if len(old) >= half:
        prefix = old[:half]
    else:
        prefix = old + chunk[: half - len(old)]
    if len(chunk) >= tail_budget:
        suffix = chunk[len(chunk) - tail_budget :]
    else:
        need = tail_budget - len(chunk)
        suffix = old[-need:] + chunk if need else chunk
    buf[:] = prefix + suffix
    return True


def _keep_scan_overlap(buf: bytearray) -> None:
    """Keep only the bytes that a split terminator could reach into."""
    overflow = len(buf) - SSE_SCAN_OVERLAP
    if overflow > 0:
        del buf[:overflow]


def parse_sse_events_from_byte_buffer(
    buf: bytearray,
    scan_state: dict[str, Any] | None = None,
    *,
    max_event_size: int | None = None,
) -> list[tuple[str | None, str]]:
    """Drain complete ``event:`` + ``data:`` events from a bytes buffer.

    Returns list of ``(event_name, data_str)`` tuples for complete events.
    Mutates ``buf`` in-place to leave only partial-event tail bytes.

    Operates on bytes; only decodes complete events as UTF-8 (raises if a
    *complete* event has invalid UTF-8, which is an upstream protocol bug).

    ``scan_state`` (optional dict) carries the incremental terminator scan
    cursor and oversized-event skip state across calls on the same buffer, so
    an unterminated event is not rescanned from offset 0 on every chunk. It
    is paired with the buffer object (``state["buffer_id"]``); replacing the
    buffer resets the cursor and skip state. ``state["oversized_events_dropped"]``
    counts events discarded for exceeding ``max_event_size``.

    ``max_event_size`` is an optional telemetry/usage consumer cap (non-positive
    disables it). It defaults to ``None``: without a cap every complete event
    is drained, as closed-response reconstruction must preserve large valid
    payloads. With a positive cap, an unterminated event is discarded once it
    exceeds ``max_event_size`` plus the terminator overlap and frames are
    ignored until its terminator arrives; complete events larger than the cap
    are dropped without decoding. Both capped drops log a warning and, when
    ``scan_state`` is supplied, increment the drop counter.
    """
    events: list[tuple[str | None, str]] = []
    if max_event_size is not None and max_event_size <= 0:
        max_event_size = None

    persist = scan_state is not None
    state = scan_state if scan_state is not None else {}
    scan_from = 0
    skipping = False
    if persist:
        buffer_id = id(buf)
        previous_id = state.get("buffer_id")
        if previous_id is not None and previous_id != buffer_id:
            state.clear()
        state["buffer_id"] = buffer_id
        raw_scan_from = state.get("scan_from", 0)
        if isinstance(raw_scan_from, int) and raw_scan_from >= 0:
            scan_from = raw_scan_from
        skipping = bool(state.get("skipping", False))

    while True:
        if skipping:
            # The tail of an oversized event: drop bytes until its terminator
            # arrives, then resume parsing the events after it.
            terminator_match = find_sse_event_terminator(buf)
            if terminator_match is None:
                _keep_scan_overlap(buf)
                if persist:
                    state["scan_from"] = 0
                break
            idx, terminator_len = terminator_match
            del buf[: idx + terminator_len]
            skipping = False
            scan_from = 0
            if persist:
                state["skipping"] = False
                state["scan_from"] = 0
            continue

        if scan_from > len(buf):
            scan_from = 0
        terminator_match = find_sse_event_terminator(buf, scan_from)
        if terminator_match is None:
            if max_event_size is not None and len(buf) > max_event_size + SSE_SCAN_OVERLAP:
                dropped_bytes = len(buf)
                _keep_scan_overlap(buf)
                skipping = True
                scan_from = 0
                if persist:
                    state["skipping"] = True
                    state["scan_from"] = 0
                    state["oversized_events_dropped"] = state.get("oversized_events_dropped", 0) + 1
                logger.warning(
                    "SSE buffer: dropping oversized unterminated event (%d bytes > %d byte cap)",
                    dropped_bytes,
                    max_event_size,
                )
                break
            if persist:
                state["scan_from"] = max(0, len(buf) - SSE_SCAN_OVERLAP)
            break

        idx, terminator_len = terminator_match
        oversized = max_event_size is not None and idx > max_event_size
        event_bytes = b"" if oversized else bytes(buf[:idx])
        del buf[: idx + terminator_len]
        scan_from = 0
        if persist:
            state["scan_from"] = 0
        if oversized:
            # Drop an oversized complete event without copying or decoding it.
            if persist:
                state["oversized_events_dropped"] = state.get("oversized_events_dropped", 0) + 1
            logger.warning(
                "SSE buffer: dropping oversized complete event (%d bytes > %d byte cap)",
                idx,
                max_event_size,
            )
            continue

        event_name: str | None = None
        data_lines: list[str] = []
        for raw_line in event_bytes.splitlines():
            line = raw_line.decode("utf-8")
            if not line:
                continue
            if line.startswith(":"):
                continue
            if line.startswith(SSE_EVENT_LINE_PREFIX):
                event_name = _field_value(line, SSE_EVENT_LINE_PREFIX)
            elif line.startswith(SSE_DATA_LINE_PREFIX):
                data_lines.append(_field_value(line, SSE_DATA_LINE_PREFIX))

        if data_lines:
            events.append((event_name, "\n".join(data_lines)))
    return events
