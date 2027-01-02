from __future__ import annotations

import time

import pytest

from headroom.transforms.compression_units import (
    CompressionUnit,
    RoutedCompressionUnit,
    compress_unit_with_router,
    compress_units_with_router,
)
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    RouterCompressionResult,
    _is_already_compressed,
)


class TokenCounter:
    def count_text(self, text: str) -> int:
        return len(text.split())


class Router:
    def __init__(self, compressed: str):
        self.compressed = compressed

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed=self.compressed,
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )


class CharacterCounter:
    def count_text(self, text: str) -> int:
        return len(text)


def test_compression_unit_uses_utf8_bytes_for_floor():
    result = compress_unit_with_router(
        CompressionUnit(
            text="你" * 256,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=512,
        ),
        router=Router("短"),
        tokenizer=CharacterCounter(),
    )

    assert result.modified is True
    assert result.reason is None


def test_compression_unit_accepts_token_shrinking_replacement():
    result = compress_unit_with_router(
        CompressionUnit(
            text="alpha beta gamma delta epsilon",
            provider="openai",
            endpoint="responses",
            role="assistant",
            item_type="message",
            metadata={"compress_assistant": "true"},
            min_bytes=1,
        ),
        router=Router("alpha beta"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is True
    assert result.tokens_saved == 3
    assert result.compressed == "alpha beta"
    assert "router:openai:responses:message:kompress" in result.transforms_applied


def test_compression_unit_keeps_lossy_unmarked_tool_output_verbatim():
    original = (
        "src/app.py:12 render shell status panel\n"
        "src/ui.py:44 draw health badge\n"
        "src/theme.py:9 set accent color"
    )
    result = compress_unit_with_router(
        CompressionUnit(
            text=original,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="local_shell_call_output",
            min_bytes=1,
        ),
        router=Router("shell output looks organized and green"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is False
    assert result.reason == "lossy_unrecoverable_tool_output"
    assert result.original == original
    assert result.compressed == original


def test_compression_unit_accepts_lossy_tool_output_when_recoverable():
    original = "alpha beta gamma delta epsilon zeta eta theta"
    result = compress_unit_with_router(
        CompressionUnit(
            text=original,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="local_shell_call_output",
            min_bytes=1,
        ),
        router=Router("summary <<ccr:abc123>>"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is True
    assert result.reason is None
    assert result.compressed == "summary <<ccr:abc123>>"


def test_compression_unit_still_compresses_non_shell_tool_output():
    result = compress_unit_with_router(
        CompressionUnit(
            text="alpha beta gamma delta epsilon zeta eta theta",
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=1,
        ),
        router=Router("summary for tool=0"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is True
    assert result.reason is None
    assert result.compressed == "summary for tool=0"


def test_compression_unit_still_compresses_assistant_text():
    result = compress_unit_with_router(
        CompressionUnit(
            text="alpha beta gamma delta epsilon",
            provider="openai",
            endpoint="responses",
            role="assistant",
            item_type="message",
            min_bytes=1,
            metadata={"compress_assistant": "true"},
        ),
        router=Router("alpha beta"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is True
    assert result.reason is None
    assert result.compressed == "alpha beta"


def test_compression_unit_rejects_non_shrinking_replacement():
    result = compress_unit_with_router(
        CompressionUnit(
            text="alpha beta",
            provider="anthropic",
            endpoint="messages",
            role="tool",
            item_type="tool_result",
            min_bytes=1,
        ),
        router=Router("alpha beta gamma"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is False
    assert result.reason == "rejected_not_smaller"
    assert result.original == "alpha beta"


def test_compression_unit_respects_cache_zone_and_floor():
    frozen = compress_unit_with_router(
        CompressionUnit(
            text="alpha beta gamma delta",
            provider="anthropic",
            endpoint="messages",
            role="tool",
            item_type="tool_result",
            cache_zone="frozen",
            min_bytes=1,
        ),
        router=Router("alpha"),
        tokenizer=TokenCounter(),
    )
    small = compress_unit_with_router(
        CompressionUnit(
            text="small text",
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=500,
        ),
        router=Router("small"),
        tokenizer=TokenCounter(),
    )

    assert frozen.modified is False
    assert frozen.reason == "cache_zone_frozen"
    assert small.modified is False
    assert small.reason == "below_unit_floor"


def test_batch_compression_preserves_provider_slot_references():
    routed = [
        RoutedCompressionUnit(
            unit=CompressionUnit(
                text="alpha beta gamma",
                provider="openai",
                endpoint="responses",
                role="assistant",
                item_type="message",
                metadata={"compress_assistant": "true"},
                min_bytes=1,
            ),
            slot=("input", 3, "output"),
        ),
        RoutedCompressionUnit(
            unit=CompressionUnit(
                text="one two three",
                provider="gemini",
                endpoint="generateContent",
                role="user",
                item_type="part.text",
                min_bytes=1,
            ),
            slot={"path": ["contents", 0, "parts", 0, "text"]},
        ),
    ]

    results = compress_units_with_router(
        routed,
        router=Router("short"),
        tokenizer=TokenCounter(),
    )

    assert results[0][0] == ("input", 3, "output")
    assert results[1][0] == {"path": ["contents", 0, "parts", 0, "text"]}
    assert [result.modified for _slot, result in results] == [True, False]


def test_compress_unit_protects_prompt_roles() -> None:
    for role, reason in [
        ("user", "protected_user_message"),
        ("developer", "protected_system_message"),
        ("system", "protected_system_message"),
        ("assistant", "protected_assistant_message"),
    ]:
        unit = CompressionUnit(
            text="alpha beta gamma delta",
            provider="openai",
            endpoint="responses",
            role=role,
            item_type="message",
            min_bytes=1,
        )

        result = compress_unit_with_router(unit, router=Router("alpha"), tokenizer=TokenCounter())

        assert result.modified is False
        assert result.reason == reason


def test_live_unit_with_retrieval_marker_compresses_surrounding_text() -> None:
    marker = "[100 items compressed to 10. Retrieve more: hash=abc123]"
    text = f"alpha beta gamma delta epsilon\n{marker}\nzeta eta theta iota kappa"

    result = compress_unit_with_router(
        CompressionUnit(
            text=text,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=1,
        ),
        router=Router("short"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is True
    assert result.reason is None
    assert result.strategy == "ccr_marker_preserving"
    assert result.compressed == f"short\n{marker}\nshort"
    assert marker in result.compressed
    assert result.tokens_saved > 0
    assert "ccr_marker_preserving" in result.transforms_applied


def test_non_live_unit_with_retrieval_marker_preserves_prefix_cache() -> None:
    marker = "[100 items compressed to 10. Retrieve more: hash=abc123]"
    text = f"alpha beta gamma delta epsilon\n{marker}\nzeta eta theta"

    result = compress_unit_with_router(
        CompressionUnit(
            text=text,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            cache_zone="prefix",
            min_bytes=1,
        ),
        router=Router("short"),
        tokenizer=TokenCounter(),
    )

    assert result.modified is False
    assert result.reason == "cache_zone_prefix"
    assert result.compressed == text


def test_long_whitespace_run_before_real_marker_stays_linear() -> None:
    marker = "[100 items compressed to 10. Retrieve more: hash=abcdef123456]"
    text = "x" + " " * 100_000 + "x\n" + marker

    started = time.perf_counter()
    result = compress_unit_with_router(
        CompressionUnit(
            text=text,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=1,
        ),
        router=Router("short"),
        tokenizer=TokenCounter(),
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0
    assert result.modified is True
    assert result.reason is None
    assert result.strategy == "ccr_marker_preserving"
    assert result.compressed == f"short\n{marker}"


def test_literal_marker_phrases_without_hash_do_not_take_marker_path() -> None:
    for phrase in (
        "Read full output: x",
        "Retrieve more: hash=",
        "Retrieve original: hash=",
        "Retrieve more: hash=badvalue",
        "Retrieve original: hash=dead-letter",
        "<<ccr:...>>",
        "<<ccr:badvalue>>",
    ):
        text = f"alpha beta gamma delta epsilon\n{phrase}"
        result = compress_unit_with_router(
            CompressionUnit(
                text=text,
                provider="openai",
                endpoint="responses",
                role="tool",
                item_type="function_call_output",
                min_bytes=1,
            ),
            router=Router("short"),
            tokenizer=TokenCounter(),
        )

        assert result.strategy != "ccr_marker_preserving", phrase
        assert result.compressed == "short"


@pytest.mark.parametrize(
    "marker",
    [
        "[100 items compressed to 10. Retrieve more: hash={h}]",
        "# [90 tokens compressed. Retrieve more: hash={h}. Expires in 5m.]",
        "Retrieve original: hash={h}",
        "Retrieve more: hash={h} lines 10-20",
        "Retrieve more: hash={h}:10-20",
        "<<ccr:{h}>>",
        "<<ccr:{h},base64,2.0KB>>",
        "<<ccr:{h} 12_rows_offloaded>>",
    ],
)
@pytest.mark.parametrize("hash_length", [12, 24, 64])
def test_real_marker_forms_are_protected(marker: str, hash_length: int) -> None:
    line = marker.format(h=("abcdef0123456789" * 4)[:hash_length])
    result = compress_unit_with_router(
        CompressionUnit(
            text=f"alpha beta gamma delta epsilon\n{line}",
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=1,
        ),
        router=Router("short"),
        tokenizer=TokenCounter(),
    )

    assert result.strategy == "ccr_marker_preserving"
    assert result.compressed == f"short\n{line}"
    assert _is_already_compressed(line)


def test_long_whitespace_run_with_literal_marker_phrase_stays_linear() -> None:
    text = "x" + " " * 100_000 + "x\nRead full output: x"

    started = time.perf_counter()
    result = compress_unit_with_router(
        CompressionUnit(
            text=text,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=1,
        ),
        router=Router("short"),
        tokenizer=TokenCounter(),
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0
    assert result.strategy == CompressionStrategy.KOMPRESS.value
    assert result.compressed == "short"


def test_gateway_file_hint_is_preserved_as_marker() -> None:
    handle = "a" * 64 + ".json"
    hint = (
        f"Read full output: GET https://gateway.example/v1/ccr/{handle} with gateway authentication"
    )
    text = f"alpha beta gamma delta epsilon\n{hint}\nzeta eta theta iota kappa"

    result = compress_unit_with_router(
        CompressionUnit(
            text=text,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=1,
        ),
        router=Router("short"),
        tokenizer=TokenCounter(),
    )

    assert result.strategy == "ccr_marker_preserving"
    assert result.compressed == f"short\n{hint}\nshort"


def test_marker_preserving_trims_unicode_whitespace() -> None:
    marker = "[100 items compressed to 10. Retrieve more: hash=abcdef123456]"
    text = (
        "\u00a0\u2003alpha beta gamma delta epsilon\n"
        + marker
        + "\n\u3000zeta eta theta iota kappa\u202f"
    )

    result = compress_unit_with_router(
        CompressionUnit(
            text=text,
            provider="openai",
            endpoint="responses",
            role="tool",
            item_type="function_call_output",
            min_bytes=1,
        ),
        router=Router("short"),
        tokenizer=TokenCounter(),
    )

    assert result.strategy == "ccr_marker_preserving"
    assert result.compressed == "\u00a0\u2003short\n" + marker + "\n\u3000short\u202f"


def test_tool_output_below_the_floor_is_folded_without_losing_a_row():
    rows = [f"src/app/handlers.py:{n}:def f{n}()" for n in (3, 17, 42, 58)]
    unit = CompressionUnit(
        text="\n".join(rows),
        provider="openai",
        endpoint="responses",
        role="tool",
        item_type="function_call_output",
        min_bytes=512,
        metadata={"fold_small": "true"},
    )

    folded = compress_unit_with_router(unit, router=ContentRouter(), tokenizer=CharacterCounter())

    assert folded.modified and folded.tokens_saved > 0
    assert folded.compressed.count("src/app/handlers.py") == 1
    assert all(row.split(":", 1)[1] in folded.compressed for row in rows)
