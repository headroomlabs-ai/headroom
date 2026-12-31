"""Tests for ReadLifecycleManager - event-driven Read lifecycle management.

Tests covering:
- Disabled by default (backward compatibility)
- Stale detection (file edited after Read)
- Superseded detection (file re-Read)
- Fresh Reads untouched
- Multiple files and complex chains
- OpenAI and Anthropic message formats
- CCR store integration
- Size gating
"""

import json
import time

import pytest

from headroom.config import ReadLifecycleConfig
from headroom.transforms.read_lifecycle import (
    ReadLifecycleManager,
)

# =============================================================================
# Helpers
# =============================================================================


def make_openai_read(tool_call_id: str, file_path: str, **extra_args: object) -> dict:
    """Create an OpenAI-format assistant message with a Read tool call."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": "Read",
                    "arguments": json.dumps({"file_path": file_path, **extra_args}),
                },
            }
        ],
    }


def make_openai_edit(tool_call_id: str, file_path: str) -> dict:
    """Create an OpenAI-format assistant message with an Edit tool call."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": "Edit",
                    "arguments": json.dumps(
                        {
                            "file_path": file_path,
                            "old_string": "old",
                            "new_string": "new",
                        }
                    ),
                },
            }
        ],
    }


def make_openai_write(tool_call_id: str, file_path: str) -> dict:
    """Create an OpenAI-format assistant message with a Write tool call."""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {
                    "name": "Write",
                    "arguments": json.dumps({"file_path": file_path, "content": "new content"}),
                },
            }
        ],
    }


def make_openai_tool_result(tool_call_id: str, content: str) -> dict:
    """Create an OpenAI-format tool result message."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": content,
    }


def make_anthropic_read(tool_call_id: str, file_path: str, **extra_args: object) -> dict:
    """Create an Anthropic-format assistant message with a Read tool call."""
    return {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": tool_call_id,
                "name": "Read",
                "input": {"file_path": file_path, **extra_args},
            }
        ],
    }


def make_anthropic_edit(tool_call_id: str, file_path: str) -> dict:
    """Create an Anthropic-format assistant message with an Edit tool call."""
    return {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": tool_call_id,
                "name": "Edit",
                "input": {
                    "file_path": file_path,
                    "old_string": "old",
                    "new_string": "new",
                },
            }
        ],
    }


def make_anthropic_tool_result(tool_call_id: str, content: str) -> dict:
    """Create an Anthropic-format user message with a tool_result block."""
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": content,
            }
        ],
    }


LARGE_CONTENT = "x" * 2000  # Well above min_size_bytes
SMALL_CONTENT = "tiny"  # Below min_size_bytes
REJECTED_EDIT = "<tool_use_error>String to replace not found in file.</tool_use_error>"


# =============================================================================
# Tests
# =============================================================================


class TestReadLifecycleDisabled:
    """Verify backward compatibility when disabled."""

    def test_disabled_when_explicitly_off(self):
        """Explicitly disabled config: no changes to messages."""
        config = ReadLifecycleConfig(enabled=False)
        assert config.enabled is False

        mgr = ReadLifecycleManager(config)
        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
        ]

        result = mgr.apply(messages)
        assert result.messages is messages  # Same object, not copied
        assert result.reads_total == 0
        assert result.transforms_applied == []

    def test_enabled_by_default(self):
        """Default config has lifecycle enabled."""
        config = ReadLifecycleConfig()
        assert config.enabled is True


class TestStaleDetection:
    """Read outputs become stale when the file is subsequently edited."""

    def test_read_then_edit_makes_stale(self):
        """Read(A) → Edit(A): Read becomes stale."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 1
        assert result.reads_fresh == 0
        # Read content should be replaced with marker
        tool_result = result.messages[1]
        assert "stale" in tool_result["content"].lower()
        assert "/src/app.py" in tool_result["content"]
        assert "hash=" in tool_result["content"]

    def test_write_makes_read_stale(self):
        """Read(A) → Write(A): Read becomes stale."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_write("w1", "/src/app.py"),
            make_openai_tool_result("w1", "write success"),
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 1
        assert "stale" in result.messages[1]["content"].lower()

    def test_edit_different_file_not_stale(self):
        """Read(A) → Edit(B): Read(A) stays fresh."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/other.py"),
            make_openai_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 0
        assert result.reads_fresh == 1
        assert result.messages[1]["content"] == LARGE_CONTENT

    def test_multiple_reads_all_stale(self):
        """Read(A) × 3 → Edit(A): all 3 Reads become stale."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_read("r2", "/src/app.py"),
            make_openai_tool_result("r2", LARGE_CONTENT + "_v2"),
            make_openai_read("r3", "/src/app.py"),
            make_openai_tool_result("r3", LARGE_CONTENT + "_v3"),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        # All 3 reads are stale (edit happened after all of them)
        assert result.reads_stale == 3
        assert result.reads_fresh == 0

    def test_compress_stale_disabled(self):
        """compress_stale=False: stale Reads are not replaced."""
        config = ReadLifecycleConfig(enabled=True, compress_stale=False)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        # With compress_stale=False but compress_superseded=True,
        # Read is superseded by nothing (only one read), and not stale → fresh
        assert result.reads_fresh == 1
        assert result.messages[1]["content"] == LARGE_CONTENT


class TestSupersededDetection:
    """Read outputs become superseded when the same file is re-Read."""

    def test_reread_makes_superseded(self):
        """Read(A) → Read(A): first Read becomes superseded."""
        config = ReadLifecycleConfig(enabled=True, compress_superseded=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_read("r2", "/src/app.py"),
            make_openai_tool_result("r2", LARGE_CONTENT + "_updated"),
        ]

        result = mgr.apply(messages)
        assert result.reads_superseded == 1
        assert result.reads_fresh == 1
        # First read replaced, second read untouched
        assert "superseded" in result.messages[1]["content"].lower()
        assert result.messages[3]["content"] == LARGE_CONTENT + "_updated"

    def test_compress_superseded_disabled(self):
        """compress_superseded=False: superseded Reads not replaced."""
        config = ReadLifecycleConfig(enabled=True, compress_superseded=False)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_read("r2", "/src/app.py"),
            make_openai_tool_result("r2", LARGE_CONTENT + "_updated"),
        ]

        result = mgr.apply(messages)
        # Both reads are fresh (superseded detection disabled)
        assert result.reads_fresh == 2
        assert result.messages[1]["content"] == LARGE_CONTENT


class TestFreshReads:
    """Fresh Reads must never be modified."""

    def test_single_read_stays_fresh(self):
        """One Read, no Edit: stays fresh."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
        ]

        result = mgr.apply(messages)
        assert result.reads_fresh == 1
        assert result.reads_stale == 0
        assert result.reads_superseded == 0
        assert result.messages[1]["content"] == LARGE_CONTENT

    def test_read_edit_read_chain(self):
        """Read(A) → Edit(A) → Read(A): first stale, second fresh."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
            make_openai_read("r2", "/src/app.py"),
            make_openai_tool_result("r2", LARGE_CONTENT + "_v2"),
        ]

        result = mgr.apply(messages)
        # First read: stale (edit happened after) AND superseded (re-read after)
        # → classified as stale (stale takes priority)
        assert result.reads_stale == 1
        # Second read: fresh (latest, no edit after)
        assert result.reads_fresh == 1
        assert "stale" in result.messages[1]["content"].lower()
        assert result.messages[5]["content"] == LARGE_CONTENT + "_v2"


class TestMultipleFiles:
    """Lifecycle management across multiple files."""

    def test_independent_files(self):
        """Read(A) → Edit(A) → Read(B): A stale, B fresh."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
            make_openai_read("r2", "/src/utils.py"),
            make_openai_tool_result("r2", LARGE_CONTENT + "_utils"),
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 1
        assert result.reads_fresh == 1
        assert "stale" in result.messages[1]["content"].lower()
        assert result.messages[5]["content"] == LARGE_CONTENT + "_utils"


class TestSizeGating:
    """Small Read outputs should be skipped."""

    def test_small_read_not_replaced(self):
        """Read output below min_size_bytes: not replaced even if stale."""
        config = ReadLifecycleConfig(enabled=True, min_size_bytes=512)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", SMALL_CONTENT),  # 4 bytes
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        # Stale but too small to replace
        assert result.messages[1]["content"] == SMALL_CONTENT


class TestAnthropicFormat:
    """Lifecycle works with Anthropic message format."""

    def test_anthropic_stale_read(self):
        """Anthropic format: Read(A) → Edit(A): Read becomes stale."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_anthropic_read("r1", "/src/app.py"),
            make_anthropic_tool_result("r1", LARGE_CONTENT),
            make_anthropic_edit("e1", "/src/app.py"),
            make_anthropic_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 1
        # Check the tool_result block inside the user message was replaced
        user_msg = result.messages[1]
        tool_result_block = user_msg["content"][0]
        assert "stale" in tool_result_block["content"].lower()
        assert "hash=" in tool_result_block["content"]

    def test_anthropic_fresh_read(self):
        """Anthropic format: single Read stays fresh."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_anthropic_read("r1", "/src/app.py"),
            make_anthropic_tool_result("r1", LARGE_CONTENT),
        ]

        result = mgr.apply(messages)
        assert result.reads_fresh == 1
        user_msg = result.messages[1]
        assert user_msg["content"][0]["content"] == LARGE_CONTENT

    def test_failed_edit_does_not_make_read_stale(self):
        """A tool_result with is_error means the edit did not happen."""
        mgr = ReadLifecycleManager(ReadLifecycleConfig(enabled=True))

        failed = make_anthropic_tool_result("e1", REJECTED_EDIT)
        failed["content"][0]["is_error"] = True
        messages = [
            make_anthropic_read("r1", "/src/app.py"),
            make_anthropic_tool_result("r1", LARGE_CONTENT),
            make_anthropic_edit("e1", "/src/app.py"),
            failed,
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 0
        assert result.reads_fresh == 1
        assert result.messages[1]["content"][0]["content"] == LARGE_CONTENT

    def test_successful_edit_after_failed_edit_still_makes_read_stale(self):
        mgr = ReadLifecycleManager(ReadLifecycleConfig(enabled=True))

        failed = make_anthropic_tool_result("e1", REJECTED_EDIT)
        failed["content"][0]["is_error"] = True
        messages = [
            make_anthropic_read("r1", "/src/app.py"),
            make_anthropic_tool_result("r1", LARGE_CONTENT),
            make_anthropic_edit("e1", "/src/app.py"),
            failed,
            make_anthropic_edit("e2", "/src/app.py"),
            make_anthropic_tool_result("e2", "edit success"),
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 1

    def test_interrupted_edit_still_makes_read_stale(self):
        """An error that is not a pre-run rejection may have changed the file."""
        mgr = ReadLifecycleManager(ReadLifecycleConfig(enabled=True))

        failed = make_anthropic_tool_result(
            "e1",
            "Interrupted: the response that made this tool call was stopped while "
            "the call was running; it may have partially or fully completed.",
        )
        failed["content"][0]["is_error"] = True
        messages = [
            make_anthropic_read("r1", "/src/app.py"),
            make_anthropic_tool_result("r1", LARGE_CONTENT),
            make_anthropic_edit("e1", "/src/app.py"),
            failed,
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 1

    def test_rejected_edit_with_text_block_content_keeps_read_fresh(self):
        mgr = ReadLifecycleManager(ReadLifecycleConfig(enabled=True))

        failed = make_anthropic_tool_result("e1", "")
        failed["content"][0]["content"] = [{"type": "text", "text": REJECTED_EDIT}]
        failed["content"][0]["is_error"] = True
        messages = [
            make_anthropic_read("r1", "/src/app.py"),
            make_anthropic_tool_result("r1", LARGE_CONTENT),
            make_anthropic_edit("e1", "/src/app.py"),
            failed,
        ]

        result = mgr.apply(messages)
        assert result.reads_stale == 0
        assert result.messages[1]["content"][0]["content"] == LARGE_CONTENT

    def test_error_result_with_non_string_tool_use_id_is_ignored(self):
        mgr = ReadLifecycleManager(ReadLifecycleConfig(enabled=True))

        bad = make_anthropic_tool_result("e1", REJECTED_EDIT)
        bad["content"][0]["tool_use_id"] = ["e1"]
        bad["content"][0]["is_error"] = True
        messages = [
            make_anthropic_read("r1", "/src/app.py"),
            make_anthropic_tool_result("r1", LARGE_CONTENT),
            bad,
        ]

        result = mgr.apply(messages)
        assert result.reads_fresh == 1
        assert result.messages[1]["content"][0]["content"] == LARGE_CONTENT


class TestCCRStoreIntegration:
    """Lifecycle manager stores originals in CCR."""

    def test_original_stored_in_ccr(self):
        """When a Read is replaced, original content is stored in CCR."""

        class MockStore:
            def __init__(self):
                self.stored = []

            def store(self, **kwargs):
                self.stored.append(kwargs)
                return "mock_hash_1234567890ab"

        mock_store = MockStore()
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config, compression_store=mock_store)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        assert len(mock_store.stored) == 1
        assert mock_store.stored[0]["original"] == LARGE_CONTENT
        assert mock_store.stored[0]["tool_name"] == "Read"
        assert "mock_hash_1234567890ab" in result.messages[1]["content"]
        assert result.ccr_hashes == ["mock_hash_1234567890ab"]

    def test_no_store_uses_content_hash(self):
        """Without CCR store, marker uses content-derived hash."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config, compression_store=None)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "edit success"),
        ]

        result = mgr.apply(messages)
        assert "hash=" in result.messages[1]["content"]


class TestTransformTracking:
    """Lifecycle transforms are tracked correctly."""

    def test_transforms_recorded(self):
        """Each replacement generates a transform entry."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_read("r2", "/src/app.py"),
            make_openai_tool_result("r2", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "done"),
        ]

        result = mgr.apply(messages)
        stale_transforms = [t for t in result.transforms_applied if "stale" in t]
        assert len(stale_transforms) == 2  # Both reads are stale

    def test_transform_tag_includes_file_path_openai(self):
        """OpenAI-format tag shape is ``read_lifecycle:<state>:<file_path>``."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)
        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "done"),
        ]

        result = mgr.apply(messages)
        assert "read_lifecycle:stale:/src/app.py" in result.transforms_applied

    def test_transform_tag_includes_file_path_anthropic(self):
        """Anthropic-format tag shape matches OpenAI tag shape."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "r1",
                        "name": "Read",
                        "input": {"file_path": "/src/notes.md"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "r1", "content": LARGE_CONTENT}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "e1",
                        "name": "Edit",
                        "input": {
                            "file_path": "/src/notes.md",
                            "old_string": "old",
                            "new_string": "new",
                        },
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "e1", "content": "done"}],
            },
        ]

        result = mgr.apply(messages)
        assert "read_lifecycle:stale:/src/notes.md" in result.transforms_applied

    def test_transform_tag_preserves_colons_in_path(self):
        """Paths containing ``:`` survive — consumers must bound their split."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)
        weird_path = "/tmp/has:colon/file.py"
        messages = [
            make_openai_read("r1", weird_path),
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", weird_path),
            make_openai_tool_result("e1", "done"),
        ]

        result = mgr.apply(messages)
        tag = next(t for t in result.transforms_applied if t.startswith("read_lifecycle:stale"))
        assert tag.split(":", 2) == ["read_lifecycle", "stale", weird_path]


class TestNoFilePathHandling:
    """Reads without parseable file_path should be left alone."""

    def test_read_without_file_path(self):
        """Read with no file_path in arguments: treated as unknown, not matched."""
        config = ReadLifecycleConfig(enabled=True)
        mgr = ReadLifecycleManager(config)

        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "r1",
                        "type": "function",
                        "function": {"name": "Read", "arguments": "{}"},
                    }
                ],
            },
            make_openai_tool_result("r1", LARGE_CONTENT),
            make_openai_edit("e1", "/src/app.py"),
            make_openai_tool_result("e1", "done"),
        ]

        result = mgr.apply(messages)
        # Can't match file_path, so Read is not classified at all
        assert result.reads_total == 0
        assert result.messages[1]["content"] == LARGE_CONTENT


def _read_then_edit(read_content: str) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "Read",
                    "input": {"file_path": "/tmp/foo.txt"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": read_content,
                }
            ],
        },
        # Edit the same file -> the Read above becomes STALE.
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t2",
                    "name": "Edit",
                    "input": {"file_path": "/tmp/foo.txt"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t2",
                    "content": "edited",
                }
            ],
        },
    ]


class TestContentRouterIntegration:
    """Regression: ContentRouter.transform must wire a real CCR store into
    ReadLifecycleManager so STALE Read markers resolve via headroom_retrieve."""

    def test_stale_read_marker_retrievable_via_compress(self, monkeypatch):
        import re

        # Force an in-memory backend so the test is hermetic.
        monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")

        from headroom import compress
        from headroom.cache.compression_store import (
            get_compression_store,
            reset_compression_store,
        )

        reset_compression_store()
        try:
            large_content = "source line\n" * 500  # above read_lifecycle min_size_bytes
            messages = _read_then_edit(large_content)

            result = compress(messages, model="claude-sonnet-4-5-20250929")

            hashes: list[str] = []
            for m in result.messages:
                content = m.get("content")
                if isinstance(content, list):
                    for b in content:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            s = b.get("content", "")
                            if isinstance(s, str):
                                hashes.extend(re.findall(r"hash=([a-f0-9]+)", s))
            assert hashes, "Expected a STALE Read marker with a hash"

            store = get_compression_store()
            entry = store.retrieve(hashes[0])
            assert entry is not None, "STALE Read marker hash not in CCR store"
            assert entry.tool_name == "Read"
            assert entry.compression_strategy == "read_lifecycle:stale"
        finally:
            # Drop the memory-backend singleton so later tests in the suite
            # see the env-driven default again.
            reset_compression_store()

    def test_lossless_router_keeps_a_stale_read(self):
        from headroom.providers import OpenAIProvider
        from headroom.tokenizer import Tokenizer
        from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

        tokenizer = Tokenizer(OpenAIProvider().get_token_counter("gpt-4o"), "gpt-4o")
        large_content = "source line\n" * 500
        router = ContentRouter(ContentRouterConfig(lossless=True))
        result = router.apply(_read_then_edit(large_content), tokenizer=tokenizer)

        assert result.messages[1]["content"][0]["content"] == large_content


class TestSupersededRangeCoverage:
    """Later reads supersede earlier ones only when their range is contained."""

    def test_partial_read_does_not_supersede_full_read(self):
        config = ReadLifecycleConfig(enabled=True, compress_stale=False, compress_superseded=True)
        messages = [
            make_openai_read("r1", "/src/app.py"),
            make_openai_read("r2", "/src/app.py", offset=0, limit=100),
        ]

        result = ReadLifecycleManager(config).apply(messages)

        assert result.reads_fresh == 2
        assert result.reads_superseded == 0

    def test_large_partial_range_history_classification_is_exact(self):
        messages = []

        def add_read(call_id: str, file_path: str, **extra_args: object) -> None:
            messages.append(make_openai_read(call_id, file_path, **extra_args))
            messages.append(make_openai_tool_result(call_id, LARGE_CONTENT))

        for i in range(17):
            add_read(f"a{i}", "/a.py", offset=10 + i, limit=5)
        add_read("a17", "/a.py", offset=0, limit=200)

        for i in range(17):
            add_read(f"b{i}", "/b.py", offset=10 + i, limit=5)
        add_read("b17", "/b.py", offset=20, limit=5)

        for i in range(17):
            add_read(f"c{i}", "/c.py", offset=10 + i, limit=5)
        add_read("c17", "/c.py")

        same_message_reads = [
            {
                "id": f"d{i}",
                "type": "function",
                "function": {"name": "Read", "arguments": json.dumps({"file_path": "/d.py"})},
            }
            for i in range(18)
        ]
        messages.append({"role": "assistant", "content": None, "tool_calls": same_message_reads})
        messages.extend(make_openai_tool_result(f"d{i}", LARGE_CONTENT) for i in range(18))

        config = ReadLifecycleConfig(enabled=True, compress_stale=False, compress_superseded=True)
        result = ReadLifecycleManager(config).apply(messages)

        # /a.py: the final wide partial read covers all 17 earlier reads.
        # /b.py: only the earlier range offset=20, limit=5 is contained.
        # /c.py: the final full read covers all 17 earlier partial reads.
        # /d.py: reads in the same message do not supersede each other.
        assert result.reads_total == 17 + 1 + 17 + 1 + 17 + 1 + 18
        assert result.reads_superseded == 17 + 1 + 17

        by_id = {
            msg["tool_call_id"]: msg["content"]
            for msg in result.messages
            if msg.get("role") == "tool"
        }
        superseded_ids = {f"a{i}" for i in range(17)} | {"b10"} | {f"c{i}" for i in range(17)}
        fresh_ids = (
            {"a17", "b17", "c17"}
            | {f"b{i}" for i in range(17) if i != 10}
            | {f"d{i}" for i in range(18)}
        )
        assert superseded_ids | fresh_ids == set(by_id)
        for call_id in superseded_ids:
            assert by_id[call_id].startswith("[Read content superseded: "), call_id
        for call_id in fresh_ids:
            assert by_id[call_id] == LARGE_CONTENT, call_id

    @pytest.mark.parametrize("pad", [0, 15], ids=["pairwise", "sweep"])
    @pytest.mark.parametrize(
        ("reread_kwargs", "result_text", "is_error"),
        [
            ({"offset": "invalid"}, REJECTED_EDIT, True),
            ({"offset": "invalid"}, LARGE_CONTENT, False),
            ({}, REJECTED_EDIT, True),
        ],
        ids=["invalid-bounds-rejected", "invalid-bounds-result", "full-reread-rejected"],
    )
    def test_invalid_or_rejected_reread_does_not_supersede_successful_read(
        self, pad: int, reread_kwargs: dict, result_text: str, is_error: bool
    ):
        messages = [
            make_anthropic_read(f"p{i}", "/src/app.py", offset=100 + i, limit=1) for i in range(pad)
        ]
        messages.append(make_anthropic_read("r0", "/src/app.py", offset=10, limit=5))
        messages.append(make_anthropic_tool_result("r0", LARGE_CONTENT))
        messages.append(make_anthropic_read("r1", "/src/app.py", **reread_kwargs))
        reread_result = make_anthropic_tool_result("r1", result_text)
        reread_result["content"][0]["is_error"] = is_error
        messages.append(reread_result)

        config = ReadLifecycleConfig(enabled=True, compress_stale=False, compress_superseded=True)
        result = ReadLifecycleManager(config).apply(messages)

        assert result.reads_total == pad + 2
        assert result.reads_superseded == 0
        assert result.reads_fresh == pad + 2
        assert result.messages[pad + 1]["content"][0]["content"] == LARGE_CONTENT
        assert result.messages[pad + 3]["content"][0]["content"] == result_text

    @pytest.mark.parametrize("pad", [0, 15], ids=["pairwise", "sweep"])
    @pytest.mark.parametrize("fmt", ["anthropic", "openai"])
    def test_is_error_false_tool_use_error_prefix_content_still_supersedes(
        self, pad: int, fmt: str
    ):
        prefix_content = "<tool_use_error>" + LARGE_CONTENT
        if fmt == "anthropic":
            messages = [
                make_anthropic_read("r0", "/src/app.py", offset=10, limit=5),
                make_anthropic_tool_result("r0", LARGE_CONTENT),
                make_anthropic_read("r1", "/src/app.py"),
            ]
            reread_result = make_anthropic_tool_result("r1", prefix_content)
            reread_result["content"][0]["is_error"] = False
            messages.append(reread_result)
        else:
            messages = [
                make_openai_read("r0", "/src/app.py", offset=10, limit=5),
                make_openai_tool_result("r0", LARGE_CONTENT),
                make_openai_read("r1", "/src/app.py"),
                {**make_openai_tool_result("r1", prefix_content), "is_error": False},
            ]
        for i in range(pad):
            if fmt == "anthropic":
                messages.append(
                    make_anthropic_read(f"p{i}", "/src/app.py", offset=100 + i, limit=1)
                )
            else:
                messages.append(make_openai_read(f"p{i}", "/src/app.py", offset=100 + i, limit=1))

        config = ReadLifecycleConfig(enabled=True, compress_stale=False, compress_superseded=True)
        result = ReadLifecycleManager(config).apply(messages)

        def result_text(message: dict) -> str:
            content = message["content"]
            return content[0]["content"] if isinstance(content, list) else content

        assert result.reads_total == pad + 2
        assert result.reads_superseded == 1
        assert result.reads_fresh == pad + 1
        assert result_text(result.messages[1]).startswith("[Read content superseded: ")
        assert result_text(result.messages[3]) == prefix_content


class TestReadLifecycleScaling:
    """Adversarial conversation shapes must not make the transform quadratic."""

    def test_many_reads_across_many_messages_stay_fast(self):
        messages = []
        call_id = 0
        for _ in range(400):
            tool_calls = []
            for _ in range(25):
                tool_calls.append(
                    {
                        "id": f"r{call_id}",
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "arguments": json.dumps({"file_path": "/src/app.py"}),
                        },
                    }
                )
                call_id += 1
            messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})

        started = time.perf_counter()
        result = ReadLifecycleManager(ReadLifecycleConfig(enabled=True)).apply(messages)
        elapsed = time.perf_counter() - started

        assert result.reads_total == 10_000
        assert elapsed < 1.0

    def test_many_reads_and_edits_stay_fast_and_classify_by_order(self):
        def tool_calls(name: str, file_path: str, prefix: str) -> list[dict]:
            return [
                {
                    "id": f"{prefix}{i}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps({"file_path": file_path}),
                    },
                }
                for i in range(3_000)
            ]

        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_calls("Edit", "/before.py", "e"),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_calls("Read", "/before.py", "r"),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_calls("Read", "/after.py", "s"),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": tool_calls("Edit", "/after.py", "f"),
            },
        ]

        started = time.perf_counter()
        result = ReadLifecycleManager(ReadLifecycleConfig(enabled=True)).apply(messages)
        elapsed = time.perf_counter() - started

        # Reads before the file's edits stay fresh; reads followed by edits
        # become stale. The edit scan must stay linear in reads + edits.
        assert result.reads_total == 6_000
        assert result.reads_stale == 3_000
        assert result.reads_fresh == 3_000
        assert elapsed < 1.0

    def test_superseded_classification_scales_on_adversarial_partial_reads(self):
        messages = []
        call_id = 0
        for _ in range(200):
            tool_calls = []
            for _ in range(20):
                tool_calls.append(
                    {
                        "id": f"r{call_id}",
                        "type": "function",
                        "function": {
                            "name": "Read",
                            "arguments": json.dumps(
                                {
                                    "file_path": "/src/app.py",
                                    "offset": call_id,
                                    "limit": 1,
                                }
                            ),
                        },
                    }
                )
                call_id += 1
            messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})

        config = ReadLifecycleConfig(enabled=True, compress_stale=False, compress_superseded=True)
        started = time.perf_counter()
        result = ReadLifecycleManager(config).apply(messages)
        elapsed = time.perf_counter() - started

        assert result.reads_total == 4_000
        assert result.reads_superseded == 0
        assert elapsed < 1.0
