"""No cut without a retrievable marker, for every lossy compressor.

A compressor that drops content must store the original in the CCR store and
point at it with a retrieval marker. When the store refuses the write (full,
disabled, failing), the only safe output is the input itself: a shortened
text with no way back is silent data loss.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import pytest

from headroom.cache.compression_store import CompressionStore, request_compression_store
from headroom.exceptions import StorageError
from headroom.transforms.code_compressor import _check_tree_sitter_available

_MARKER_HASH_RE = re.compile(r"hash=([0-9a-fA-F]{12,64})|<<ccr:([0-9a-fA-F]{12,64})")


class _RefusingStore(CompressionStore):
    """A CCR store that refuses every write, as a full or failing one does."""

    def store(self, *args: Any, **kwargs: Any) -> str:
        raise StorageError("CCR store refused the write")


def _python_source() -> str:
    functions = "\n\n".join(
        f"def handler_{i}(request, retries=3):\n"
        f'    """Handle request kind {i}."""\n'
        + "".join(
            f"    value_{j} = request.get('field_{j}', {j}) * retries + {i}\n" for j in range(12)
        )
        + f"    return value_0 + value_11 + {i}\n"
        for i in range(30)
    )
    return f"import os\nimport sys\n\n\n{functions}\n"


def _log() -> str:
    lines = []
    for i in range(400):
        if i % 97 == 50:
            lines.append(f"2026-12-17 10:{i % 60:02d}:00 ERROR worker-{i % 7} failed job {i}")
        else:
            lines.append(
                f"2026-12-17 10:{i % 60:02d}:00 INFO worker-{i % 7} processed item {i} in {i % 13}ms"
            )
    return "\n".join(lines) + "\n"


def _search_results() -> str:
    return "\n".join(
        f"src/module_{i % 9}/file_{i % 23}.py:{i + 10}:    result = compute_value(item_{i}, flag={i % 2})"
        for i in range(300)
    )


def _search_with_unparsed_lines() -> str:
    # Lines the parser rejects are dropped although every match is kept.
    rows = "".join(f"a.py:{i}:x = {i}\n" for i in range(1, 5))
    return "grep: build: Is a directory\nBinary file x.bin matches\na.py:0:x = 0\n" + rows


def _diff() -> str:
    out = []
    for f in range(4):
        out += [
            f"diff --git a/pkg/file_{f}.py b/pkg/file_{f}.py",
            f"--- a/pkg/file_{f}.py",
            f"+++ b/pkg/file_{f}.py",
        ]
        for h in range(14):
            start = h * 40 + 1
            out.append(f"@@ -{start},13 +{start},13 @@ def block_{h}():")
            out += [f"     context_line_{h}_{k} = {k}" for k in range(6)]
            out += [f"-    old_value_{h} = {h}", f"+    new_value_{h} = {h + 1}"]
            out += [f"     trailing_line_{h}_{k} = {k}" for k in range(6)]
    return "\n".join(out) + "\n"


def _code(content: str) -> str:
    from headroom.transforms.code_compressor import CodeAwareCompressor

    return CodeAwareCompressor().compress(content, language="python").compressed


def _log_compress(content: str) -> str:
    from headroom.transforms.log_compressor import LogCompressor

    return LogCompressor().compress(content).compressed


def _search(content: str) -> str:
    from headroom.transforms.search_compressor import SearchCompressor

    return SearchCompressor().compress(content).compressed


def _search_grouped(content: str) -> str:
    from headroom.transforms.search_compressor import SearchCompressor, SearchCompressorConfig

    return SearchCompressor(SearchCompressorConfig(group_by_file=True)).compress(content).compressed


def _diff_compress(content: str) -> str:
    from headroom.transforms.diff_compressor import DiffCompressor

    return DiffCompressor().compress(content).compressed


def _universal(content: str) -> str:
    from headroom.compression.universal import UniversalCompressor, UniversalCompressorConfig

    compressor = UniversalCompressor(
        UniversalCompressorConfig(use_magika=False, use_kompress=False)
    )
    # It keeps originals in a private store with no constructor hook; point
    # it at the request's store so the refusing store is the one it uses.
    from headroom.cache.compression_store import get_compression_store

    compressor._ccr_store = get_compression_store()
    result = compressor.compress(content)
    # The marker is the result's key, not text: render it like the others.
    if result.ccr_key is None:
        return result.compressed
    return f"{result.compressed}\n[Retrieve original: hash={result.ccr_key}]"


class _StubKompress:
    """Stands in for the Kompress model (not available in CI): keeps every
    fourth line and stores the original as Kompress does."""

    def is_ready(self) -> bool:
        return True

    def compress(self, content: str, ccr_original: str | None = None, **_: Any) -> Any:
        from types import SimpleNamespace

        from headroom.transforms.kompress_compressor import (
            ccr_retrieval_marker,
            store_kompress_in_ccr,
        )

        source = ccr_original if ccr_original is not None else content
        kept = "\n".join(content.splitlines()[::4])
        key = store_kompress_in_ccr(source, kept, len(source.split()))
        if key is None:
            return SimpleNamespace(compressed=content, compressed_tokens=len(content) // 4)
        out = kept + ccr_retrieval_marker(len(content.split()), len(kept.split()), source, key)
        return SimpleNamespace(compressed=out, compressed_tokens=len(out) // 4)


def _relevance_split(content: str) -> str:
    """A log routed with a user question: the relevance split Kompresses its tails."""
    from headroom.transforms.content_router import ContentRouter

    router = ContentRouter()
    router._get_kompress = lambda: _StubKompress()  # type: ignore[method-assign]
    result = router.compress(content, context="why did worker-3 fail job 50?")
    assert "relevance_split" in result.strategy_chain or result.compressed == content
    return result.compressed


CASES: list[tuple[str, Callable[[str], str], Callable[[], str]]] = [
    ("code", _code, _python_source),
    ("log", _log_compress, _log),
    ("search", _search, _search_results),
    ("search_unparsed_lines", _search, _search_with_unparsed_lines),
    # Path grouping alone is lossless, but here it would also drop lines.
    ("search_grouped_unparsed_lines", _search_grouped, _search_with_unparsed_lines),
    ("diff", _diff_compress, _diff),
    ("relevance_split", _relevance_split, _log),
    ("universal", _universal, _log),
]


def _marker_hashes(text: str) -> set[str]:
    return {(a or b).lower() for a, b in _MARKER_HASH_RE.findall(text)}


@pytest.mark.parametrize(
    ("compress", "make_input"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_store_refusal_keeps_the_input_whole(
    compress: Callable[[str], str], make_input: Callable[[], str]
) -> None:
    original = make_input()
    with request_compression_store(_RefusingStore()):
        out = compress(original)

    assert out == original, "a cut went out although its original could not be stored"


# Below the search CCR gate (10 matches), the probe has no marker even with a
# working store, so it goes back whole there too: no cut to check.
# Without tree-sitter (the [code] extra) the code compressor makes no cut at
# all, so that case has nothing to check there.
MARKED_CASES = [
    pytest.param(
        compress,
        make_input,
        id=name,
        marks=pytest.mark.skipif(
            name == "code" and not _check_tree_sitter_available(),
            reason="tree-sitter not installed",
        ),
    )
    for name, compress, make_input in CASES
    if not name.endswith("unparsed_lines")
]


@pytest.mark.parametrize(("compress", "make_input"), MARKED_CASES)
def test_with_a_working_store_every_cut_is_retrievable(
    compress: Callable[[str], str], make_input: Callable[[], str]
) -> None:
    original = make_input()
    store = CompressionStore()
    with request_compression_store(store):
        out = compress(original)

    assert out != original, "fixture does not exercise a cut"
    hashes = _marker_hashes(out)
    assert hashes, "a cut went out with no retrieval marker"
    # Every marker resolves to the whole input, so a reader holding only the
    # tool output can recompute and redeem it; a section's hash it cannot.
    assert all(
        (entry := store.retrieve(h)) is not None and entry.original_content == original
        for h in hashes
    )


def test_ccr_off_by_configuration_keeps_the_unmarked_cut() -> None:
    """The operator's no-marker mode (``enable_ccr=False``) still compresses."""
    from headroom.transforms.log_compressor import LogCompressor, LogCompressorConfig

    original = _log()
    with request_compression_store(_RefusingStore()):
        out = LogCompressor(LogCompressorConfig(enable_ccr=False)).compress(original).compressed

    assert len(out) < len(original)
    assert not _marker_hashes(out)


class _ZeroRunTokenizer:
    """One token per character, except a run of 24 zeros is one token.

    Under it the real hash costs 23 tokens more than a ``"0" * 24`` stand-in
    of the same length, so a footer sized with the stand-in undercounts.
    """

    def count_text(self, text: str) -> int:
        return len(text.replace("0" * 24, "\0"))


def test_code_footer_is_sized_with_its_real_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reported count is the real one, and a cut the footer eats up is refused."""
    from types import SimpleNamespace

    from headroom.transforms import code_compressor as cc

    original = "def handler(request):\n" + "    value = request.get('field') * 3\n" * 20
    tokenizer = _ZeroRunTokenizer()
    candidate = [""]
    structure = SimpleNamespace(function_bodies=[], imports=[], function_signatures=[])
    monkeypatch.setattr(cc, "_check_tree_sitter_available", lambda: True)
    monkeypatch.setattr(cc.CodeAwareCompressor, "_verify_syntax", lambda *_a, **_k: True)
    monkeypatch.setattr(
        cc.CodeAwareCompressor,
        "_compress_with_ast",
        lambda *_a, **_k: (candidate[0], structure, {}),
    )

    outcomes = set()
    # Body lengths across the band where the real footer, but not the
    # stand-in, pushes the output past the input.
    for body_len in range(len(original) - 120, len(original) - 40):
        candidate[0] = original[:body_len]
        store = CompressionStore()
        with request_compression_store(store):
            result = cc.CodeAwareCompressor().compress(
                original, language="python", tokenizer=tokenizer
            )
        out = result.compressed
        assert result.compressed_tokens == tokenizer.count_text(out)
        if out == original:
            outcomes.add("whole")
            assert not store.get_stats()["entry_count"]
        else:
            outcomes.add("cut")
            assert result.compressed_tokens < result.original_tokens
            assert store.retrieve(result.cache_key).original_content == original
    assert outcomes == {"whole", "cut"}, "band does not straddle the savings gate"


def test_diff_trim_the_footer_outgrows_goes_back_whole() -> None:
    """A light trim whose retrieval footer outweighs it is not a saving."""
    import json
    from pathlib import Path

    from headroom.transforms.diff_compressor import DiffCompressor, DiffCompressorConfig

    fixture = Path(__file__).parent / "parity/fixtures/diff_compressor/5d950a94b8c22480.json"
    fx = json.loads(fixture.read_text())
    original = fx["input"]
    store = CompressionStore()
    with request_compression_store(store):
        result = DiffCompressor(DiffCompressorConfig(**fx["config"])).compress(original)

    assert len(fx["output"]["compressed"]) > len(original), "fixture no longer outgrows"
    assert result.compressed == original
    assert store.get_stats()["entry_count"] == 0


def test_search_grouping_keeps_a_newline_terminated_input_grouped() -> None:
    """The flat render's missing final newline is not a dropped match."""
    from headroom.transforms.search_compressor import SearchCompressor, SearchCompressorConfig

    rows = [
        "src/very/long/path/to/module.py:10:def alpha():",
        "src/very/long/path/to/module.py:20:def beta():",
        "src/very/long/path/to/module.py:30:def gamma():",
        "src/other.py:5:class Other:",
    ]
    original = "\n".join(rows) + "\n"
    out = SearchCompressor(SearchCompressorConfig(group_by_file=True)).compress(original).compressed

    assert "src/very/long/path/to/module.py" in out.splitlines()
    assert "10:def alpha():" in out.splitlines()


def test_search_grouping_that_saves_nothing_goes_back_whole() -> None:
    """One hit per file: the grouped form only adds separators."""
    from headroom.transforms.search_compressor import SearchCompressor, SearchCompressorConfig

    original = "".join(f"{name}.py:1:hit\n" for name in "abcde")
    out = SearchCompressor(SearchCompressorConfig(group_by_file=True)).compress(original).compressed

    assert out == original


def test_diff_cut_that_saves_tokens_but_not_characters_is_kept() -> None:
    """Dense CJK context traded for an ASCII footer still saves tokens."""
    import json
    from pathlib import Path

    from headroom.tokenizers.estimator import EstimatingTokenCounter
    from headroom.transforms.diff_compressor import DiffCompressor, DiffCompressorConfig

    fixture = Path(__file__).parent / "parity/fixtures/diff_compressor/5d950a94b8c22480.json"
    fx = json.loads(fixture.read_text())
    original = fx["input"].replace("    return user.is_valid()", "    # " + "验证用户身份" * 12)
    assert original != fx["input"]
    store = CompressionStore()
    with request_compression_store(store):
        result = DiffCompressor(DiffCompressorConfig(**fx["config"])).compress(original)

    estimate = EstimatingTokenCounter().count_text
    assert result.compressed != original
    assert len(result.compressed) > len(original)
    assert estimate(result.compressed) < estimate(original)
    assert result.cache_key is not None
    assert store.retrieve(result.cache_key).original_content == original
