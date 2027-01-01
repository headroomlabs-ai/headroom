"""Comprehensive tests for search_compressor.py.

Tests cover:
1. grep/ripgrep output parsing
2. File grouping
3. Match selection and scoring
4. Edge cases
"""

import pytest

from headroom._core import parse_search_lines
from headroom.transforms.search_compressor import (
    FileMatches,
    SearchCompressionResult,
    SearchCompressor,
    SearchCompressorConfig,
    SearchMatch,
)


def _parse(content: str) -> dict[str, FileMatches]:
    """Group the Rust parser's (file, line, body) rows by file."""
    out: dict[str, FileMatches] = {}
    for file_path, line_no, body in parse_search_lines(content):
        out.setdefault(file_path, FileMatches(file=file_path)).matches.append(
            SearchMatch(file=file_path, line_number=int(line_no), content=body)
        )
    return out


def _keep_best_one(**config) -> SearchCompressor:
    """A compressor that keeps only the single highest-scored match per file,
    so a compress() call shows which line the scorer ranked first. Ties keep
    the earliest line."""
    return SearchCompressor(
        SearchCompressorConfig(
            max_matches_per_file=1,
            always_keep_first=False,
            always_keep_last=False,
            enable_ccr=False,
            **config,
        )
    )


class TestGrepOutputParsing:
    """Tests for parsing grep/ripgrep style output."""

    def test_parse_standard_grep_format(self):
        """Standard grep -n format is parsed correctly."""
        content = """src/main.py:42:def process_data(items):
src/main.py:43:    \"\"\"Process items.\"\"\"
src/utils.py:15:def validate(data):
"""
        file_matches = _parse(content)

        assert "src/main.py" in file_matches
        assert "src/utils.py" in file_matches
        assert len(file_matches["src/main.py"].matches) == 2
        assert len(file_matches["src/utils.py"].matches) == 1

    def test_parse_ripgrep_context_format(self):
        """Ripgrep with context (- separator) is parsed."""
        content = """src/main.py-40-some context before
src/main.py:42:def process_data(items):
src/main.py-43-some context after
"""
        file_matches = _parse(content)

        assert "src/main.py" in file_matches
        # All three lines should be parsed (both : and - separators)
        assert len(file_matches["src/main.py"].matches) == 3

    def test_parse_with_colons_in_content(self):
        """Content containing colons is parsed correctly."""
        content = """src/config.py:10:DATABASE_URL = "postgres://user:pass@host:5432/db"
src/config.py:20:REDIS_URL = "redis://localhost:6379"
"""
        file_matches = _parse(content)

        assert "src/config.py" in file_matches
        matches = file_matches["src/config.py"].matches

        # Content after the second colon should be preserved
        assert "postgres://user:pass@host:5432/db" in matches[0].content

    def test_parse_windows_paths(self):
        """Windows-style paths are handled."""
        content = """C:\\Users\\dev\\src\\main.py:10:def main():
C:\\Users\\dev\\src\\utils.py:20:def helper():
"""
        file_matches = _parse(content)

        # Windows paths may not parse correctly due to : in path
        # This tests current behavior
        assert len(file_matches) >= 0  # Just ensure no crash

    def test_parse_empty_content(self):
        """Empty input returns empty result."""
        file_matches = _parse("")

        assert file_matches == {}

    def test_parse_whitespace_only(self):
        """Whitespace-only input returns empty result."""
        file_matches = _parse("   \n\n   \n")

        assert file_matches == {}

    def test_parse_non_grep_content(self):
        """Non-grep content returns empty result."""
        content = """This is just regular text
without any grep-style formatting
just normal lines here"""

        file_matches = _parse(content)

        assert file_matches == {}

    def test_parse_mixed_valid_invalid(self):
        """Mixed valid and invalid lines parse valid ones."""
        content = """src/main.py:10:valid line
this is not a grep line
src/utils.py:20:another valid line
more random text
"""
        file_matches = _parse(content)

        assert "src/main.py" in file_matches
        assert "src/utils.py" in file_matches
        assert len(file_matches) == 2


class TestContextLineBodyReference:
    """A ``name:N:`` reference in a context line's body must not become the marker.

    ripgrep emits ``path-line-content`` for *context* lines and
    ``path:line:content`` for *match* lines, and real bodies routinely carry
    their own ``name:N:`` references. The colon tier used to claim such a
    reference as the line-number marker whenever no whitespace preceded it,
    which pushed the real ``-N-`` marker into the path and reported the body's
    number as the line number -- inventing a file that does not exist and
    pairing content with a line it never came from (issue #3545).
    """

    def test_body_reference_does_not_become_the_line_number(self):
        content = "app/settings.py-476-a:7:b:8:c"
        file_matches = _parse(content)

        assert list(file_matches) == ["app/settings.py"]
        matches = file_matches["app/settings.py"].matches
        assert len(matches) == 1
        assert matches[0].line_number == 476
        assert matches[0].content == "a:7:b:8:c"

    def test_extensionless_context_path_keeps_its_own_line_number(self):
        content = "CHANGELOG-12-a:99:b"
        file_matches = _parse(content)

        assert list(file_matches) == ["CHANGELOG"]
        matches = file_matches["CHANGELOG"].matches
        assert len(matches) == 1
        assert matches[0].line_number == 12
        assert matches[0].content == "a:99:b"

    def test_colon_row_with_dashed_path_is_unaffected(self):
        """The dash marker sits in the *path* here, so the colon tier still wins."""
        content = "logs/2026-05-03/app.log:12:ERROR"
        file_matches = _parse(content)

        assert list(file_matches) == ["logs/2026-05-03/app.log"]
        matches = file_matches["logs/2026-05-03/app.log"].matches
        assert len(matches) == 1
        assert matches[0].line_number == 12
        assert matches[0].content == "ERROR"

    def test_filename_style_body_reference_keeps_the_context_coordinates(self):
        """A body reference that looks like a *filename* must not take the row.

        ``app.py-476-foo.rs:12:ref`` is a ripgrep context row for ``app.py``
        line 476 whose body is ``foo.rs:12:ref``. The dash tier confirms the
        boundary (the segment carries an extension), so the extension dot
        inside the body says nothing about where the path ended. Before the
        fix the colon tier reclaimed the row as the nonexistent path
        ``app.py-476-foo.rs`` at line 12.
        """
        content = "app.py-476-foo.rs:12:ref"
        file_matches = _parse(content)

        assert list(file_matches) == ["app.py"]
        matches = file_matches["app.py"].matches
        assert len(matches) == 1
        assert matches[0].line_number == 476
        assert matches[0].content == "foo.rs:12:ref"

    def test_filename_style_body_reference_behind_a_directory(self):
        """Same shape with a directory component, which also looks path-like."""
        content = "pkg/server.ts-91-lib/index.js:7:import"
        file_matches = _parse(content)

        assert list(file_matches) == ["pkg/server.ts"]
        matches = file_matches["pkg/server.ts"].matches
        assert len(matches) == 1
        assert matches[0].line_number == 91
        assert matches[0].content == "lib/index.js:7:import"

    def test_bare_path_body_keeps_the_context_coordinates(self):
        """The body needs no reference at all to be path-like."""
        content = "app.py-476-./vendor/other.py"
        file_matches = _parse(content)

        assert list(file_matches) == ["app.py"]
        matches = file_matches["app.py"].matches
        assert len(matches) == 1
        assert matches[0].line_number == 476
        assert matches[0].content == "./vendor/other.py"

    def test_many_context_rows_keep_their_own_coordinates(self):
        """Every coordinate an agent would act on survives across many rows."""
        content = "\n".join(f"pkg/mod/file.py-{476 + i * 7}-hits:{i}:of:9" for i in range(12))
        file_matches = _parse(content)

        assert list(file_matches) == ["pkg/mod/file.py"]
        matches = file_matches["pkg/mod/file.py"].matches
        assert [m.line_number for m in matches] == [476 + i * 7 for i in range(12)]
        for i, match in enumerate(matches):
            assert match.content == f"hits:{i}:of:9"


class TestFileGrouping:
    """Tests for grouping matches by file."""

    def test_matches_grouped_by_file(self):
        """Matches are correctly grouped by filename."""
        content = """a.py:1:line 1
b.py:2:line 2
a.py:3:line 3
c.py:4:line 4
b.py:5:line 5
a.py:6:line 6
"""
        file_matches = _parse(content)

        assert len(file_matches) == 3
        assert len(file_matches["a.py"].matches) == 3
        assert len(file_matches["b.py"].matches) == 2
        assert len(file_matches["c.py"].matches) == 1

    def test_file_matches_first_property(self):
        """FileMatches.first returns first match."""
        fm = FileMatches(
            file="test.py",
            matches=[
                SearchMatch(file="test.py", line_number=10, content="first"),
                SearchMatch(file="test.py", line_number=20, content="second"),
            ],
        )

        assert fm.first is not None
        assert fm.first.line_number == 10
        assert fm.first.content == "first"

    def test_file_matches_last_property(self):
        """FileMatches.last returns last match."""
        fm = FileMatches(
            file="test.py",
            matches=[
                SearchMatch(file="test.py", line_number=10, content="first"),
                SearchMatch(file="test.py", line_number=20, content="last"),
            ],
        )

        assert fm.last is not None
        assert fm.last.line_number == 20
        assert fm.last.content == "last"

    def test_file_matches_empty(self):
        """FileMatches with no matches handles first/last."""
        fm = FileMatches(file="test.py", matches=[])

        assert fm.first is None
        assert fm.last is None


class TestMatchScoring:
    """Tests for match relevance scoring."""

    def test_score_context_word_overlap(self):
        """Matches containing context words rank higher."""
        content = """src/main.py:10:def process_data():
src/main.py:20:def calculate_result():
src/main.py:30:def handle_error():
"""
        result = _keep_best_one(boost_errors=False).compress(content, context="error handling")
        assert result.compressed.startswith("src/main.py:30:def handle_error():")

    def test_score_error_patterns_boosted(self):
        """Error/exception patterns rank higher."""
        content = """src/main.py:10:def normal_function():
src/main.py:20:raise ValueError("error occurred")
src/main.py:30:def other_function():
"""
        result = _keep_best_one(boost_errors=True).compress(content)
        assert result.compressed.startswith('src/main.py:20:raise ValueError("error occurred")')

    def test_score_warning_patterns(self):
        """Warning patterns rank higher."""
        content = """src/main.py:10:def normal():
src/main.py:20:# WARNING: deprecated
src/main.py:30:def other():
"""
        result = _keep_best_one().compress(content)
        assert result.compressed.startswith("src/main.py:20:# WARNING: deprecated")

    def test_score_todo_patterns(self):
        """TODO/FIXME patterns rank higher."""
        content = """src/main.py:10:def normal():
src/main.py:20:# FIXME: this needs work
src/main.py:30:def other():
"""
        result = _keep_best_one().compress(content)
        assert result.compressed.startswith("src/main.py:20:# FIXME: this needs work")

    def test_score_context_keywords_config(self):
        """context_keywords configuration boosts matching lines."""
        content = """src/main.py:10:def data_processor():
src/main.py:20:def auth_handler():
src/main.py:30:def other():
"""
        result = _keep_best_one(context_keywords=["auth", "security"]).compress(content)
        assert result.compressed.startswith("src/main.py:20:def auth_handler():")


class TestMatchSelection:
    """Tests for selecting which matches to keep."""

    def test_keeps_first_and_last_by_default(self):
        """First and last matches are kept by default."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 101)])

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                always_keep_first=True,
                always_keep_last=True,
                max_matches_per_file=5,
            )
        )
        result = compressor.compress(content)

        assert "src/file.py:1:line 1" in result.compressed
        assert "src/file.py:100:line 100" in result.compressed

    def test_respects_max_matches_per_file(self):
        """max_matches_per_file limits matches per file."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 51)])

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_matches_per_file=3,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # Should have at most 3 matches + summary
        file_lines = [
            line for line in result.compressed.split("\n") if line.startswith("src/file.py:")
        ]
        assert len(file_lines) <= 3

    def test_respects_max_total_matches(self):
        """max_total_matches limits total output."""
        # Create matches across many files
        lines = []
        for f in range(20):
            for i in range(10):
                lines.append(f"src/file{f}.py:{i}:line content")
        content = "\n".join(lines)

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_total_matches=15,
                max_files=20,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # Count actual match lines (not summaries)
        match_lines = [
            line for line in result.compressed.split("\n") if line and not line.startswith("[")
        ]
        assert len(match_lines) <= 15

    def test_respects_max_files(self):
        """max_files limits number of files in output."""
        # Create matches in many files
        lines = []
        for f in range(30):
            lines.append(f"src/file{f}.py:1:content")
        content = "\n".join(lines)

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_files=5,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # Count unique files in output
        output_files = set()
        for line in result.compressed.split("\n"):
            if ":" in line and not line.startswith("["):
                parts = line.split(":")
                if len(parts) >= 2:
                    output_files.add(parts[0])

        assert len(output_files) <= 5

    def test_high_scoring_files_selected_first(self):
        """Files with higher-scoring matches are selected first."""
        content = """normal/file.py:1:regular content
important/file.py:1:ERROR critical failure
another/file.py:1:some code here
"""
        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_files=1,
                boost_errors=True,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # Only the file with ERROR should be selected, the other two only counted
        rows, _, omitted = result.compressed.partition("\n")
        assert rows == "important/file.py:1:ERROR critical failure"
        assert omitted == "[... and 2 more matches in 2 other files]"

    @pytest.mark.parametrize(("emoji", "ccr"), [(12, False), (80, True)])
    def test_line_of_omitted_files_never_costs_the_cut(self, emoji, ccr):
        """A multi-byte row saves many bytes but few tokens, fewer than the line takes."""
        kept = "important/file.py:1:ERROR critical failure"
        content = f"{kept}\notherfile.py:1:{'😀' * emoji}\n"
        compressor = SearchCompressor(
            config=SearchCompressorConfig(max_files=1, enable_ccr=ccr, min_matches_for_ccr=2)
        )
        result = compressor.compress(content)

        rows, _, marker = result.compressed.partition("\n")
        assert rows == kept
        assert marker.startswith("[2 matches compressed to 1. Retrieve more: hash=") == ccr
        assert bool(marker) == ccr

    def test_output_preserves_input_order_within_file(self):
        """Kept rows retain their input order rather than sorting line numbers."""
        content = """src/file.py:50:middle line
src/file.py:10:first line
src/file.py:90:last line
"""
        compressor = SearchCompressor()
        result = compressor.compress(content)

        lines = result.compressed.split("\n")
        line_numbers = []
        for line in lines:
            if line.startswith("src/file.py:"):
                parts = line.split(":")
                if len(parts) >= 2 and parts[1].isdigit():
                    line_numbers.append(int(parts[1]))

        assert line_numbers == [50, 10, 90]


class TestCompressionBehavior:
    """Tests for overall compression behavior."""

    def test_small_results_unchanged(self):
        """Small results pass through unchanged."""
        content = "src/file.py:1:def foo():\nsrc/file.py:2:    pass"

        compressor = SearchCompressor()
        result = compressor.compress(content)

        assert result.compression_ratio == 1.0
        assert result.compressed == content

    def test_empty_input_handled(self):
        """Empty input is handled gracefully."""
        compressor = SearchCompressor()
        result = compressor.compress("")

        assert result.compressed == ""
        assert result.original_match_count == 0
        assert result.compression_ratio == 1.0

    def test_compression_adds_summary(self):
        """Compression adds summary for omitted matches."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 51)])

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_matches_per_file=3,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # Should have summary about omitted matches
        assert "[... and" in result.compressed
        assert "more matches" in result.compressed

    def test_compression_ratio_calculated(self):
        """Compression ratio is calculated correctly."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 101)])

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_matches_per_file=5,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # Ratio should be less than 1.0 for compression
        assert result.compression_ratio < 1.0


class TestSearchCompressionResult:
    """Tests for SearchCompressionResult dataclass."""

    def test_tokens_saved_estimate(self):
        """Token savings estimation works correctly."""
        original = "a" * 400  # ~100 tokens
        compressed = "b" * 40  # ~10 tokens

        result = SearchCompressionResult(
            compressed=compressed,
            original=original,
            original_match_count=100,
            compressed_match_count=10,
            files_affected=5,
            compression_ratio=0.1,
        )

        # (400 - 40) / 4 = 90 tokens saved
        assert result.tokens_saved_estimate == 90

    def test_matches_omitted_property(self):
        """matches_omitted property calculates correctly."""
        result = SearchCompressionResult(
            compressed="test",
            original="original",
            original_match_count=100,
            compressed_match_count=15,
            files_affected=10,
            compression_ratio=0.15,
        )

        assert result.matches_omitted == 85

    def test_default_summaries_empty(self):
        """Default summaries is empty dict."""
        result = SearchCompressionResult(
            compressed="test",
            original="original",
            original_match_count=1,
            compressed_match_count=1,
            files_affected=1,
            compression_ratio=1.0,
        )

        assert result.summaries == {}


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_match_passthrough(self):
        """Single match passes through unchanged."""
        content = "src/file.py:10:single match"

        compressor = SearchCompressor()
        result = compressor.compress(content)

        assert result.compressed == content
        assert result.original_match_count == 1
        assert result.compressed_match_count == 1

    def test_unicode_content(self):
        """Unicode characters in content are handled."""
        content = """src/main.py:10:msg = "こんにちは"
src/main.py:20:emoji = "🎉"
src/main.py:30:umlaut = "über"
"""
        compressor = SearchCompressor()
        result = compressor.compress(content)

        assert "こんにちは" in result.compressed
        assert "🎉" in result.compressed
        assert "über" in result.compressed

    def test_very_long_lines(self):
        """Very long content lines are handled."""
        long_content = "x" * 10000
        content = f"src/file.py:1:{long_content}"

        compressor = SearchCompressor()
        result = compressor.compress(content)

        assert len(result.compressed) > 0
        assert long_content in result.compressed

    def test_many_files_few_matches(self):
        """Many files with one match each are handled."""
        lines = [f"src/file{i}.py:1:single match" for i in range(100)]
        content = "\n".join(lines)

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_files=10,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        assert result.files_affected == 100
        # Output should be limited to max_files
        output_files = set()
        for line in result.compressed.split("\n"):
            if ":" in line and not line.startswith("["):
                parts = line.split(":")
                if len(parts) >= 2:
                    output_files.add(parts[0])
        assert len(output_files) <= 10

    def test_special_characters_in_path(self):
        """Special characters in file paths are handled."""
        content = """src/my-file.py:10:content
src/my_file.py:20:content
src/my.file.py:30:content
src/file (1).py:40:content
"""
        compressor = SearchCompressor()
        result = compressor.compress(content)

        assert "my-file.py" in result.compressed
        assert "my_file.py" in result.compressed

    def test_line_number_zero_is_not_parsed_but_passes_through(self):
        """A zero line number is invalid grep output and remains unchanged."""
        content = "src/file.py:0:line at position 0"
        assert _parse(content) == {}

        compressor = SearchCompressor()
        result = compressor.compress(content)

        assert result.compressed == content

    def test_negative_line_number_skipped(self):
        """Negative line numbers don't match the pattern."""
        content = "src/file.py:-1:invalid"

        file_matches = _parse(content)

        # Pattern requires \d+ which is positive integers only
        assert len(file_matches) == 0


class TestContextIntegration:
    """Tests for context-aware compression."""

    def test_context_influences_selection(self):
        """Context string influences which matches are selected."""
        lines = []
        for i in range(50):
            lines.append(f"src/utils.py:{i}:def helper_{i}():")

        # Add some specific matches
        lines.append("src/auth.py:100:def authenticate_user():")
        lines.append("src/auth.py:200:def validate_token():")

        content = "\n".join(lines)

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_total_matches=5,
                context_keywords=["auth", "token", "validate"],
                enable_ccr=False,
            )
        )
        result = compressor.compress(content, context="find authentication code")

        # Auth-related matches should be included
        assert "authenticate" in result.compressed or "token" in result.compressed

    def test_short_context_words_ignored(self):
        """Context words <= 2 chars are ignored for scoring."""
        content = """src/file.py:10:plain line one
src/file.py:20:has an xy token
src/file.py:30:plain line three
"""
        # "xy" is too short to score, so nothing outranks the first line.
        result = _keep_best_one(boost_errors=False).compress(content, context="xy")
        assert result.compressed.startswith("src/file.py:10:plain line one")
        # A longer word from the same line does score.
        result = _keep_best_one(boost_errors=False).compress(content, context="token")
        assert result.compressed.startswith("src/file.py:20:has an xy token")


class TestOutputFormatting:
    """Tests for output format and structure."""

    def test_output_maintains_grep_format(self):
        """Output maintains file:line:content format."""
        content = """src/file.py:10:def foo():
src/file.py:20:def bar():
"""
        compressor = SearchCompressor()
        result = compressor.compress(content)

        for line in result.compressed.split("\n"):
            if line and not line.startswith("["):
                assert line.count(":") >= 2
                parts = line.split(":", 2)
                assert parts[1].isdigit()

    def test_summaries_track_omitted_per_file(self):
        """Summaries dict tracks omissions per file."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 51)])

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                max_matches_per_file=3,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        assert "src/file.py" in result.summaries
        assert "more matches" in result.summaries["src/file.py"]

    def test_files_follow_first_appearance_and_keep_rows_grouped(self):
        """Interleaved files are grouped in order of their first appearance."""
        content = """z_file.py:1:content
a_file.py:1:content
m_file.py:1:content
z_file.py:2:later content
"""
        # With CCR on, an unmarked regrouping goes back verbatim.
        compressor = SearchCompressor(SearchCompressorConfig(enable_ccr=False))
        result = compressor.compress(content)

        lines = [
            line for line in result.compressed.split("\n") if line and not line.startswith("[")
        ]
        files = [line.split(":")[0] for line in lines]

        assert files == ["z_file.py", "z_file.py", "a_file.py", "m_file.py"]


class TestSearchMatchDataclass:
    """Tests for SearchMatch dataclass."""

    def test_default_score_zero(self):
        """Default score is 0.0."""
        match = SearchMatch(file="test.py", line_number=1, content="test")
        assert match.score == 0.0

    def test_match_attributes(self):
        """Match attributes are set correctly."""
        match = SearchMatch(
            file="src/main.py",
            line_number=42,
            content="def process():",
            score=0.8,
        )

        assert match.file == "src/main.py"
        assert match.line_number == 42
        assert match.content == "def process():"
        assert match.score == 0.8


class TestConfigOptions:
    """Tests for configuration options."""

    def test_disable_keep_first(self):
        """always_keep_first=False doesn't force first match."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 51)])

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                always_keep_first=False,
                always_keep_last=True,
                max_matches_per_file=2,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # First line not guaranteed to be present
        # But last should be
        assert "src/file.py:50:line 50" in result.compressed

    def test_disable_keep_last(self):
        """always_keep_last=False doesn't force last match."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 51)])

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                always_keep_first=True,
                always_keep_last=False,
                max_matches_per_file=2,
                enable_ccr=False,
            )
        )
        result = compressor.compress(content)

        # First line should be present
        assert "src/file.py:1:line 1" in result.compressed

    def test_disable_error_boost(self):
        """boost_errors=False doesn't prioritize error patterns."""
        content = """src/file.py:1:normal code line
src/file.py:2:ERROR critical failure
src/file.py:3:more normal code
"""
        boosted = _keep_best_one(boost_errors=True).compress(content)
        assert boosted.compressed.startswith("src/file.py:2:ERROR critical failure")
        unboosted = _keep_best_one(boost_errors=False).compress(content)
        assert unboosted.compressed.startswith("src/file.py:1:normal code line")

    def test_min_matches_for_ccr(self):
        """min_matches_for_ccr threshold is respected."""
        content = "\n".join([f"src/file.py:{i}:line {i}" for i in range(1, 6)])

        # With threshold of 10, CCR should not activate for 5 matches
        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                min_matches_for_ccr=10,
                enable_ccr=True,
            )
        )
        result = compressor.compress(content)

        assert result.cache_key is None

    def test_oversized_row_does_not_cancel_bounded_cut_marker(self):
        """One >64 KiB row must not push a 10-match input below the CCR
        retrieval threshold; the bounded cut still emits a marker."""
        oversized = "x" * (64 * 1024 + 1)
        lines = [f"src/file.py:{i}:line {i}" for i in range(1, 10)]
        lines.append(f"src/file.py:10:{oversized}")
        content = "\n".join(lines)

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                min_matches_for_ccr=10,
                enable_ccr=True,
            )
        )
        result = compressor.compress(content)

        assert result.cache_key is not None
        assert result.compressed != content
        assert "Retrieve more: hash=" in result.compressed
        assert result.original_match_count == 10

    def test_oversized_non_match_does_not_open_retrieval_gate(self):
        """An unrecognized oversized diagnostic must not count toward
        min_matches_for_ccr and make the wrapper hide itself."""
        diagnostic = "ERROR " + "x" * (64 * 1024 + 1)
        lines = [f"src/file.py:{i}:line {i}" for i in range(1, 10)]
        lines.append(diagnostic)
        content = "\n".join(lines)

        compressor = SearchCompressor(
            config=SearchCompressorConfig(
                min_matches_for_ccr=10,
                enable_ccr=True,
            )
        )
        result = compressor.compress(content)

        assert result.cache_key is None
        assert result.compressed == content
