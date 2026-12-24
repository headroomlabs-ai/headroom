"""Event-driven Read lifecycle management.

Detects stale and superseded Read tool outputs in conversation messages and
replaces them with compact markers + CCR hashes. Fresh Reads are never touched.

A Read becomes STALE when its file is subsequently edited — the content in
context is factually wrong. A Read becomes SUPERSEDED when the same file is
re-Read — the content is redundant. Both are provably safe to replace.

Real-world data shows 75% of Read output bytes fall into these two categories:
- 67% stale (file edited after Read)
- 12% superseded (file re-Read later)
- Only 20% are fresh (untouched)

NOTE: a first-sight repeat-Read dedup mechanism (DEDUP_REPEAT) was
prototyped here and removed — `headroom audit-reads` measured
byte-identical repeats at 0.1% of Read bytes on real traffic. If a
deployment's audit shows otherwise, the implementation is in git history
on the feat/compression-extraction branch.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from ..config import (
    _MUTATING_TOOL_NAMES,
    _READ_TOOL_NAMES,
    ReadLifecycleConfig,
)

logger = logging.getLogger(__name__)

_PAIRWISE_READ_LIMIT = 16
_ToolCallMetadata = tuple[str, str | None, int | None, int | None, int, bool]


def _optional_int(value: Any) -> int | None:
    """Return ``value`` only when it is a real integer (not a JSON bool)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_read_bounds(args: dict[str, Any]) -> tuple[int | None, int | None, bool]:
    """Extract Read offset/limit and whether any supplied bound was invalid."""
    raw_offset = args.get("offset")
    raw_limit = args.get("limit")
    offset = _optional_int(raw_offset)
    limit = _optional_int(raw_limit)
    valid = (raw_offset is None or offset is not None) and (raw_limit is None or limit is not None)
    return offset, limit, valid


class ReadState(str, Enum):
    """Lifecycle state of a Read output."""

    FRESH = "fresh"  # Latest read, no subsequent edit — leave untouched
    STALE = "stale"  # File was edited after this Read — content is wrong
    SUPERSEDED = "superseded"  # File was re-Read after this Read — content is redundant


@dataclass
class FileOperation:
    """A single file operation observed in the conversation."""

    msg_index: int  # Position in messages[]
    tool_call_id: str
    tool_name: str
    file_path: str
    operation: str  # "read" | "edit" | "write"
    content_size: int = 0  # Size of tool_result content (for reads only)
    read_offset: int | None = None  # Line offset for partial reads
    read_limit: int | None = None  # Line limit for partial reads
    read_invalid: bool = False  # Rejected/re-read with malformed bounds — covers nothing


@dataclass
class ReadClassification:
    """Classification of a single Read output."""

    msg_index: int
    tool_call_id: str
    file_path: str
    state: ReadState
    content_size: int


def _format_read_lifecycle_transform(classification: ReadClassification) -> str:
    """Format a read_lifecycle transform tag including the source file path.

    Shape: ``read_lifecycle:<state>:<file_path>``. Consumers splitting on ``:``
    must bound the split to 3 parts so paths containing ``:`` are preserved.
    """
    path = classification.file_path or ""
    return f"read_lifecycle:{classification.state.value}:{path}"


@dataclass
class ReadLifecycleResult:
    """Output of lifecycle management pass."""

    messages: list[dict[str, Any]]
    reads_total: int = 0
    reads_stale: int = 0
    reads_superseded: int = 0
    reads_fresh: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    transforms_applied: list[str] = field(default_factory=list)
    ccr_hashes: list[str] = field(default_factory=list)


def _rejected_before_running(content: Any) -> bool:
    """True when a tool_result's text is a ``<tool_use_error>`` validation error."""
    if isinstance(content, list):
        content = next(
            (b.get("text") for b in content if isinstance(b, dict) and b.get("type") == "text"),
            None,
        )
    return isinstance(content, str) and content.lstrip().startswith("<tool_use_error>")


_NOTICE_PREFIXES = ("[Read content stale: ", "[Read content superseded: ")


def is_lifecycle_notice(content: str) -> bool:
    """True when ``content`` is a Read this pass already replaced."""
    return content.startswith(_NOTICE_PREFIXES)


class ReadLifecycleManager:
    """Event-driven Read lifecycle management.

    Pre-processes messages[] to identify and replace stale/superseded Read outputs.
    Operates before ContentRouter, independent of tool exclusion logic.
    """

    def __init__(
        self,
        config: ReadLifecycleConfig,
        compression_store: Any | None = None,
        *,
        retrieval_markers: bool = True,
    ):
        """``retrieval_markers=False`` is for callers that cannot resolve a
        ``Retrieve original: hash=`` pointer: a replaced Read then gets the
        stale/superseded notice alone, and nothing is written to the store."""
        self.config = config
        self.store = compression_store
        self.retrieval_markers = retrieval_markers

    def apply(
        self,
        messages: list[dict[str, Any]],
        frozen_message_count: int = 0,
    ) -> ReadLifecycleResult:
        """Apply lifecycle management to messages.

        Single-pass analysis, targeted replacement of stale/superseded Reads.

        Args:
            messages: Conversation messages.
            frozen_message_count: Number of leading messages in the provider's
                prefix cache. Stale/superseded Reads in the frozen prefix are
                skipped to avoid invalidating the cache.
        """
        if not self.config.enabled:
            return ReadLifecycleResult(messages=messages)

        # Phase 1: Build tool metadata and file operation index
        tool_metadata = self._build_tool_metadata(messages)
        file_ops = self._build_file_operation_index(messages, tool_metadata)

        # Phase 2: Classify each Read
        classifications = self._classify_reads(file_ops)

        if not classifications:
            return ReadLifecycleResult(messages=messages)

        # Phase 3: Filter out replacements in frozen prefix
        if frozen_message_count > 0:
            frozen_skipped = sum(
                1
                for c in classifications
                if c.state != ReadState.FRESH and c.msg_index < frozen_message_count
            )
            if frozen_skipped > 0:
                logger.info(
                    "ReadLifecycle: skipping %d stale/superseded replacements "
                    "in frozen prefix (first %d messages)",
                    frozen_skipped,
                    frozen_message_count,
                )
                # Re-classify frozen stale/superseded as FRESH to skip replacement
                for c in classifications:
                    if c.msg_index < frozen_message_count and c.state != ReadState.FRESH:
                        c.state = ReadState.FRESH

        # Phase 4: Replace stale/superseded content
        return self._apply_lifecycle(messages, classifications)

    def _build_tool_metadata(self, messages: list[dict[str, Any]]) -> dict[str, _ToolCallMetadata]:
        """Build tool_call_id → (tool_name, file_path, offset, limit, msg_index).

        Scans assistant messages for tool calls, extracts name and file_path
        from tool inputs. Handles both OpenAI and Anthropic formats.
        """
        # Maps tool_call_id → (name, file_path, offset, limit, message index)
        metadata: dict[str, _ToolCallMetadata] = {}

        for msg_idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                continue

            # OpenAI format: tool_calls array
            for tc in msg.get("tool_calls") or []:  # coalesce None (OpenAI tool_calls:null)
                if not isinstance(tc, dict):
                    continue
                tc_id = tc.get("id", "")
                func = tc.get("function")
                if not isinstance(func, dict):  # "function": null / non-object
                    continue
                name = func.get("name", "")
                if not tc_id or not name:
                    continue

                file_path = None
                offset = None
                limit = None
                bounds_valid = True
                try:
                    args = json.loads(func.get("arguments", "{}"))
                except (json.JSONDecodeError, TypeError):
                    args = None
                if isinstance(args, dict):  # arguments may decode to a list/str/number
                    file_path = args.get("file_path") or args.get("path")
                    offset, limit, bounds_valid = _parse_read_bounds(args)
                # file_path is a dict key downstream; an unhashable value must not reach it.
                if not isinstance(file_path, str):
                    file_path = None
                self._record_tool_metadata(
                    metadata, tc_id, name, file_path, offset, limit, msg_idx, bounds_valid
                )

            # Anthropic format: content blocks with type=tool_use
            content = msg.get("content", [])
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                tc_id = block.get("id", "")
                name = block.get("name", "")
                if not tc_id or not name:
                    continue

                inp = block.get("input", {})
                file_path = None
                offset = None
                limit = None
                bounds_valid = True
                if isinstance(inp, dict):
                    file_path = inp.get("file_path") or inp.get("path")
                    offset, limit, bounds_valid = _parse_read_bounds(inp)
                if not isinstance(file_path, str):
                    file_path = None
                self._record_tool_metadata(
                    metadata, tc_id, name, file_path, offset, limit, msg_idx, bounds_valid
                )

        return metadata

    @staticmethod
    def _record_tool_metadata(
        metadata: dict[str, _ToolCallMetadata],
        tc_id: str,
        name: str,
        file_path: str | None,
        offset: int | None,
        limit: int | None,
        msg_idx: int,
        bounds_valid: bool,
    ) -> None:
        # Duplicate ids keep the first-seen message index (matching the old
        # message scan) while the latest call's arguments still win.
        previous = metadata.get(tc_id)
        if previous is not None:
            msg_idx = previous[4]
        metadata[tc_id] = (name, file_path, offset, limit, msg_idx, bounds_valid)

    def _build_file_operation_index(
        self,
        messages: list[dict[str, Any]],
        tool_metadata: dict[str, _ToolCallMetadata],
    ) -> dict[str, list[FileOperation]]:
        """Build file_path → [FileOperation] index in a single pass.

        Groups all Read/Edit/Write operations by file_path for lifecycle analysis.
        """
        file_ops: dict[str, list[FileOperation]] = defaultdict(list)
        failed_ids = self._failed_tool_use_ids(messages)
        errored_ids = self._errored_tool_use_ids(messages)

        for tc_id, (name, file_path, offset, limit, msg_idx, bounds_valid) in tool_metadata.items():
            if not file_path:
                continue

            if name in _READ_TOOL_NAMES:
                operation = "read"
            elif name in _MUTATING_TOOL_NAMES and tc_id not in failed_ids:
                # A failed Edit/Write left the file unchanged, so earlier Reads stay valid.
                operation = "edit"
            else:
                continue

            file_ops[file_path].append(
                FileOperation(
                    msg_index=msg_idx,
                    tool_call_id=tc_id,
                    tool_name=name,
                    file_path=file_path,
                    operation=operation,
                    read_offset=offset if operation == "read" else None,
                    read_limit=limit if operation == "read" else None,
                    read_invalid=(
                        operation == "read"
                        and (not bounds_valid or tc_id in errored_ids or tc_id in failed_ids)
                    ),
                )
            )

        return dict(file_ops)

    @staticmethod
    def _errored_tool_use_ids(messages: list[dict[str, Any]]) -> set[str]:
        """Ids whose tool result is an error and therefore not Read coverage."""
        errored: set[str] = set()
        for msg in messages:
            if msg.get("role") == "tool":
                tool_call_id = msg.get("tool_call_id")
                if isinstance(tool_call_id, str) and (
                    msg.get("is_error") or _rejected_before_running(msg.get("content"))
                ):
                    errored.add(tool_call_id)
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                tool_use_id = block.get("tool_use_id")
                if isinstance(tool_use_id, str) and (
                    block.get("is_error") or _rejected_before_running(block.get("content"))
                ):
                    errored.add(tool_use_id)
        return errored

    @staticmethod
    def _failed_tool_use_ids(messages: list[dict[str, Any]]) -> set[str]:
        """Ids of Anthropic tool_use blocks that were rejected before they ran.

        Only an is_error tool_result whose text is a ``<tool_use_error>`` (the
        harness's pre-execution validation, e.g. "String to replace not found")
        proves the file was not touched. Any other error, such as a call that was
        interrupted and "may have partially or fully completed", still counts as
        an edit.
        """
        failed: set[str] = set()
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and block.get("is_error")
                ):
                    continue
                tool_use_id = block.get("tool_use_id")
                if isinstance(tool_use_id, str) and _rejected_before_running(block.get("content")):
                    failed.add(tool_use_id)
        return failed

    @staticmethod
    def _read_bounds(read: FileOperation) -> tuple[int, int] | Literal["invalid"] | None:
        """Return partial bounds, None for a full read, or "invalid" for bad bounds."""
        if read.read_invalid:
            return "invalid"
        raw_offset = read.read_offset
        raw_limit = read.read_limit
        if (raw_offset is not None and _optional_int(raw_offset) is None) or (
            raw_limit is not None and _optional_int(raw_limit) is None
        ):
            return "invalid"
        if raw_offset is None and raw_limit is None:
            return None
        start = raw_offset or 0
        return start, start + (raw_limit or 2000)

    @staticmethod
    def _read_covers(later: FileOperation, earlier: FileOperation) -> bool:
        """Check if `later` read fully covers the line range of `earlier`.

        A full-file read (no offset/limit) covers everything.
        A partial read only covers another partial if its range is a superset.
        Rejected or malformed reads cover nothing.
        """
        later_bounds = ReadLifecycleManager._read_bounds(later)
        earlier_bounds = ReadLifecycleManager._read_bounds(earlier)
        if later_bounds == "invalid" or earlier_bounds == "invalid":
            return False
        if later_bounds is None:
            return True
        if earlier_bounds is None:
            return False
        return later_bounds[0] <= earlier_bounds[0] and later_bounds[1] >= earlier_bounds[1]

    def _superseded_read_flags(self, reads: list[FileOperation]) -> list[bool]:
        """Return per-read flags for a later read fully covering this read.

        Small files keep the direct pairwise check. Larger files sweep from the
        latest message backwards, using a suffix flag for full-file reads and
        prefix maxima over partial-read starts, so classification is not
        quadratic on adversarial Read histories.
        """
        if len(reads) <= _PAIRWISE_READ_LIMIT:
            return [
                any(r.msg_index > read.msg_index and self._read_covers(r, read) for r in reads)
                for read in reads
            ]

        bounds = [self._read_bounds(read) for read in reads]
        flags = [False] * len(reads)

        partial_starts = sorted({b[0] for b in bounds if isinstance(b, tuple)})
        start_index = {start: idx + 1 for idx, start in enumerate(partial_starts)}
        tree: list[int | None] = [None] * (len(partial_starts) + 1)

        def update(index: int, end: int) -> None:
            while index < len(tree):
                current = tree[index]
                if current is None or end > current:
                    tree[index] = end
                index += index & -index

        def prefix_max(index: int) -> int | None:
            best: int | None = None
            while index > 0:
                current = tree[index]
                if current is not None and (best is None or current > best):
                    best = current
                index -= index & -index
            return best

        order = list(range(len(reads)))
        ascending = all(reads[i].msg_index <= reads[i + 1].msg_index for i in range(len(reads) - 1))
        if ascending:
            order.reverse()
        else:
            order.sort(key=lambda i: reads[i].msg_index, reverse=True)

        later_full = False
        pos = 0
        while pos < len(order):
            msg_index = reads[order[pos]].msg_index
            group_end = pos + 1
            while group_end < len(order) and reads[order[group_end]].msg_index == msg_index:
                group_end += 1
            group = order[pos:group_end]

            for i in group:
                read_bounds = bounds[i]
                if read_bounds == "invalid":
                    flags[i] = False
                elif read_bounds is None:
                    flags[i] = later_full
                elif later_full:
                    flags[i] = True
                else:
                    best_end = prefix_max(start_index[read_bounds[0]])
                    flags[i] = best_end is not None and best_end >= read_bounds[1]

            for i in group:
                read_bounds = bounds[i]
                if read_bounds == "invalid":
                    continue
                if read_bounds is None:
                    later_full = True
                else:
                    update(start_index[read_bounds[0]], read_bounds[1])

            pos = group_end

        return flags

    def _classify_reads(self, file_ops: dict[str, list[FileOperation]]) -> list[ReadClassification]:
        """Classify each Read as fresh, stale, or superseded."""
        classifications: list[ReadClassification] = []

        for file_path, ops in file_ops.items():
            reads = [op for op in ops if op.operation == "read"]
            edits = [op for op in ops if op.operation == "edit"]

            if not reads:
                continue

            last_edit_index = (
                max((e.msg_index for e in edits), default=-1) if self.config.compress_stale else -1
            )
            # A partial read (offset=100, limit=50) is NOT superseded by a
            # different partial read (offset=200, limit=50) — they cover
            # different lines. Only supersede when a later read contains all
            # the lines of this read.
            superseded = (
                self._superseded_read_flags(reads)
                if self.config.compress_superseded
                else [False] * len(reads)
            )
            for read_op, is_superseded in zip(reads, superseded, strict=True):
                # Check stale: any edit/write of this file AFTER this read?
                is_stale = self.config.compress_stale and last_edit_index > read_op.msg_index

                if is_stale:
                    state = ReadState.STALE
                elif is_superseded:
                    state = ReadState.SUPERSEDED
                else:
                    state = ReadState.FRESH

                classifications.append(
                    ReadClassification(
                        msg_index=read_op.msg_index,
                        tool_call_id=read_op.tool_call_id,
                        file_path=file_path,
                        state=state,
                        content_size=read_op.content_size,
                    )
                )

        return classifications

    def _apply_lifecycle(
        self,
        messages: list[dict[str, Any]],
        classifications: list[ReadClassification],
    ) -> ReadLifecycleResult:
        """Replace stale/superseded Read content with markers."""
        # Build lookup: tool_call_id → classification (for non-fresh reads)
        replacements: dict[str, ReadClassification] = {
            c.tool_call_id: c for c in classifications if c.state != ReadState.FRESH
        }

        if not replacements:
            return ReadLifecycleResult(
                messages=messages,
                reads_total=len(classifications),
                reads_fresh=len(classifications),
            )

        result_messages: list[dict[str, Any]] = []
        transforms: list[str] = []
        ccr_hashes: list[str] = []
        bytes_before = 0
        bytes_after = 0
        counts = dict.fromkeys(ReadState, 0)

        for c in classifications:
            counts[c.state] += 1

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            # OpenAI format: role=tool with tool_call_id
            if role == "tool":
                tc_id = msg.get("tool_call_id", "")
                classification = replacements.get(tc_id)
                if classification and isinstance(content, str):
                    replaced, marker, ccr_hash = self._replace_content(content, classification)
                    if replaced:
                        result_messages.append({**msg, "content": marker})
                        transforms.append(_format_read_lifecycle_transform(classification))
                        if ccr_hash:
                            ccr_hashes.append(ccr_hash)
                        bytes_before += len(content.encode("utf-8"))
                        bytes_after += len(marker.encode("utf-8"))
                        continue

            # Anthropic format: content blocks list
            if isinstance(content, list):
                new_blocks, block_replaced = self._process_anthropic_blocks(
                    content, replacements, transforms, ccr_hashes
                )
                if block_replaced:
                    result_messages.append({**msg, "content": new_blocks})
                    continue

            result_messages.append(msg)

        return ReadLifecycleResult(
            messages=result_messages,
            reads_total=len(classifications),
            reads_stale=counts[ReadState.STALE],
            reads_superseded=counts[ReadState.SUPERSEDED],
            reads_fresh=counts[ReadState.FRESH],
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            transforms_applied=transforms,
            ccr_hashes=ccr_hashes,
        )

    def _process_anthropic_blocks(
        self,
        content_blocks: list[Any],
        replacements: dict[str, ReadClassification],
        transforms: list[str],
        ccr_hashes: list[str],
    ) -> tuple[list[Any], bool]:
        """Process Anthropic-format content blocks for lifecycle replacement."""
        new_blocks = []
        any_replaced = False

        for block in content_blocks:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                new_blocks.append(block)
                continue

            tc_id = block.get("tool_use_id", "")
            classification = replacements.get(tc_id)
            tool_content = block.get("content", "")

            if classification and isinstance(tool_content, str):
                replaced, marker, ccr_hash = self._replace_content(tool_content, classification)
                if replaced:
                    new_blocks.append({**block, "content": marker})
                    transforms.append(_format_read_lifecycle_transform(classification))
                    if ccr_hash:
                        ccr_hashes.append(ccr_hash)
                    any_replaced = True
                    continue

            new_blocks.append(block)

        return new_blocks, any_replaced

    def _replace_content(
        self, content: str, classification: ReadClassification
    ) -> tuple[bool, str, str | None]:
        """Replace Read content with a lifecycle marker.

        Returns (was_replaced, marker_text, ccr_hash).
        """
        content_bytes = len(content.encode("utf-8"))

        # Skip tiny outputs
        if content_bytes < self.config.min_size_bytes:
            return False, content, None

        file_display = classification.file_path or "unknown"
        if not self.retrieval_markers:
            return True, self._notice(classification.state, file_display, None), None

        # Best-effort CCR persistence (mirrors read_maturation.py): a store
        # failure must not break compress(), and keeps the Read verbatim — a
        # marker would point at an original nobody stored.
        ccr_hash = hashlib.sha256(content.encode()).hexdigest()[:24]
        if self.store is not None:
            try:
                ccr_hash = self.store.store(
                    original=content,
                    compressed="",
                    tool_name="Read",
                    tool_call_id=classification.tool_call_id,
                    compression_strategy=f"read_lifecycle:{classification.state.value}",
                    explicit_hash=ccr_hash,
                )
            except Exception as e:  # noqa: BLE001 - storage failure must not break the request
                logger.warning(
                    "read_lifecycle: CCR store failed for %s: %s",
                    classification.tool_call_id,
                    e,
                )
                return False, content, None

        return True, self._notice(classification.state, file_display, ccr_hash), ccr_hash

    @staticmethod
    def _notice(state: ReadState, file_display: str, ccr_hash: str | None) -> str:
        # NOTE: the literal phrase "Retrieve original: hash=" is load-bearing —
        # the compression-pinning checks in ContentRouter and the
        # marker-preserving regex in compression_units.py match on it. The
        # hashless form is not pinned: it stays intact because Read is in
        # DEFAULT_EXCLUDE_TOOLS and the notice is far below any size floor.
        retrieve = f" Retrieve original: hash={ccr_hash}" if ccr_hash else ""
        if state == ReadState.STALE:
            return (
                f"[Read content stale: {file_display} was modified after this read — "
                f"re-read the file for current content.{retrieve}]"
            )
        return (
            f"[Read content superseded: {file_display} was re-read later — "
            f"re-read the file if needed.{retrieve}]"
        )
