"""Rust-backed search-results compressor.

Phase 3e.2 ported the implementation to
`crates/headroom-core/src/transforms/search_compressor.rs`. This module
is now a thin shim that:

1. Keeps the public dataclass surface (`SearchMatch`, `FileMatches`,
   `SearchCompressorConfig`, `SearchCompressionResult`) so existing
   call sites (`ContentRouter._get_search_compressor`) and tests don't
   change.
2. Routes `SearchCompressor.compress()` entirely through the Rust
   implementation, picking up the parser bug fixes and the
   `signals::LineImportanceDetector` trait consumer pattern.

# Bug fixes the Rust port carries (and this shim therefore inherits)

* **Windows paths.** Pre-3e.2 `_GREP_PATTERN`/`_RG_CONTEXT_PATTERN`
  regexes treated the drive-letter colon (`C:\\Users\\…`) as the
  line-number-marker separator and silently dropped every Windows-
  formatted line from `file_matches`. The Rust parser detects the
  drive prefix and starts the line-number scan after it.
* **Filenames with `-`.** Pre-3e.2 `_RG_CONTEXT_PATTERN` excluded
  dashes from the path (`[^:-]+`), so legitimate names like
  `pre-commit-config.yaml-42-line` parsed wrong. The Rust parser
  anchors on the *line-number marker* — earliest `<sep>\\d+<sep>` in
  the line — so paths can contain dashes.
* **CCR storage failures are loud.** The previous Python class
  swallowed all exceptions from the compression store. Storage
  failures now surface to logs.

# CCR plumbing note

The Rust crate carries an internal CCR store for unit testing, but
the production CCR path remains the Python `CompressionStore`. The
shim picks up the Rust-emitted `cache_key` and writes the original
through to the Python store, so retrievability semantics match
exactly what the previous Python implementation provided.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

from .base import rust_cut_retrievable, saves_tokens

# ─── Public dataclasses (preserve existing import surface) ──────────────────


@dataclass
class SearchMatch:
    """A single search match."""

    file: str
    line_number: int
    content: str
    score: float = 0.0


@dataclass
class FileMatches:
    """All matches in a single file."""

    file: str
    matches: list[SearchMatch] = field(default_factory=list)

    @property
    def first(self) -> SearchMatch | None:
        return self.matches[0] if self.matches else None

    @property
    def last(self) -> SearchMatch | None:
        return self.matches[-1] if self.matches else None


@dataclass
class SearchCompressorConfig:
    """Configuration for search result compression."""

    max_matches_per_file: int = 5
    always_keep_first: bool = True
    always_keep_last: bool = True
    max_total_matches: int = 30
    max_files: int = 15
    context_keywords: list[str] = field(default_factory=list)
    boost_errors: bool = True
    enable_ccr: bool = True
    min_matches_for_ccr: int = 10
    # Group output by file (`rg --heading` style): path emitted once per
    # file, then `line:content` rows. Removes per-match path repetition.
    # Default False (classic `file:line:content`); the proxy enables it
    # in token mode.
    group_by_file: bool = False


@dataclass
class SearchCompressionResult:
    """Result of search result compression."""

    compressed: str
    original: str
    original_match_count: int
    compressed_match_count: int
    files_affected: int
    compression_ratio: float
    cache_key: str | None = None
    summaries: dict[str, str] = field(default_factory=dict)

    @property
    def tokens_saved_estimate(self) -> int:
        """Estimate tokens saved (rough: 1 token per 4 chars)."""
        chars_saved = len(self.original) - len(self.compressed)
        return max(0, chars_saved // 4)

    @property
    def matches_omitted(self) -> int:
        return self.original_match_count - self.compressed_match_count


# ─── Compressor (Rust-backed) ───────────────────────────────────────────────


class SearchCompressor:
    """Compresses grep/ripgrep search results via the Rust port.

    Drop-in replacement for the retired Python class. `compress()`
    delegates to Rust end-to-end.
    """

    def __init__(self, config: SearchCompressorConfig | None = None) -> None:
        # Hard import — no fallback. If the wheel is missing, the user
        # must build it (scripts/build_rust_extension.sh) or install a
        # prebuilt one. Failing loudly here is better than silently
        # degrading; see feedback memory `feedback_no_silent_fallbacks.md`.
        from headroom._core import (
            SearchCompressor as _RustSearchCompressor,
        )
        from headroom._core import (
            SearchCompressorConfig as _RustSearchCompressorConfig,
        )

        cfg = config or SearchCompressorConfig()
        self.config = cfg

        # Every cut carries a retrieval marker (ratio gate 1.0): below the
        # old 0.8 gate the dropped matches went out with no way back.
        def rust_compressor(
            group_by_file: bool, name_omitted_files: bool = True
        ) -> _RustSearchCompressor:
            return _RustSearchCompressor(
                _RustSearchCompressorConfig(
                    max_matches_per_file=cfg.max_matches_per_file,
                    always_keep_first=cfg.always_keep_first,
                    always_keep_last=cfg.always_keep_last,
                    max_total_matches=cfg.max_total_matches,
                    max_files=cfg.max_files,
                    context_keywords=list(cfg.context_keywords),
                    boost_errors=cfg.boost_errors,
                    enable_ccr=cfg.enable_ccr,
                    min_matches_for_ccr=cfg.min_matches_for_ccr,
                    min_compression_ratio_for_ccr=1.0,
                    group_by_file=group_by_file,
                    name_omitted_files=name_omitted_files,
                )
            )

        grouped = getattr(cfg, "group_by_file", False)
        self._rust = rust_compressor(grouped)
        self._rust_unnamed = rust_compressor(grouped, name_omitted_files=False)
        # Path grouping rewrites every line without dropping one. To tell
        # that lossless reformat from a cut, the same input runs through the
        # ungrouped compressor: if it comes back unchanged, nothing was cut.
        self._rust_flat = rust_compressor(False) if grouped else None

    # ─── Public API ─────────────────────────────────────────────────────

    def compress(
        self,
        content: str,
        context: str = "",
        bias: float = 1.0,
    ) -> SearchCompressionResult:
        rust_result = self._rust.compress(content, context, bias)
        # Rust sizes the line of omitted files in bytes, so for multi-byte text
        # it can cost more tokens than the cut saves. The cut matters more.
        if rust_result.compressed != content and not saves_tokens(content, rust_result.compressed):
            rust_result = self._rust_unnamed.compress(content, context, bias)
        cache_key: str | None = rust_result.cache_key
        # Mirror the original Python: persist to the production CCR
        # store. The Rust crate already wrote to its in-memory test
        # store; promote that to the long-lived Python store so the
        # marker remains retrievable beyond the request lifecycle.
        # A lossless regrouping needs no marker, but must still save tokens.
        lossless_regroup = cache_key is None and self._is_lossless_regroup(content, context, bias)
        if not rust_cut_retrievable(
            content,
            rust_result.compressed,
            cache_key,
            enable_ccr=self.config.enable_ccr and not lossless_regroup,
            source="search",
        ):
            return SearchCompressionResult(  # no stored original, so nothing may be cut
                compressed=content,
                original=content,
                original_match_count=rust_result.original_match_count,
                compressed_match_count=rust_result.original_match_count,
                files_affected=rust_result.files_affected,
                compression_ratio=1.0,
            )

        summaries = dict(cast("dict[str, str]", rust_result.summaries))
        return SearchCompressionResult(
            compressed=rust_result.compressed,
            original=content,
            original_match_count=rust_result.original_match_count,
            compressed_match_count=rust_result.compressed_match_count,
            files_affected=rust_result.files_affected,
            compression_ratio=rust_result.compression_ratio,
            cache_key=cache_key,
            summaries=summaries,
        )

    def _is_lossless_regroup(self, content: str, context: str, bias: float) -> bool:
        """Whether grouped output keeps every input line, so needs no marker."""
        if self._rust_flat is None:
            return False
        # The grouped heading drops a row's leading whitespace, which the
        # flat render keeps: " a.py:1:x" would land under "a.py".
        if any(line[:1].isspace() for line in content.splitlines()):
            return False
        # The flat render also drops the final newline: a format change, not a cut.
        flat = self._rust_flat.compress(content, context, bias).compressed
        return bool(flat == content.removesuffix("\n"))


__all__ = [
    "SearchCompressor",
    "SearchCompressorConfig",
    "SearchCompressionResult",
    "SearchMatch",
    "FileMatches",
]
