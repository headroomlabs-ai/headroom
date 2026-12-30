"""Line-numbered (``cat -n``-style) Read outputs of Python source are not
Python: the compressor returns them unchanged. Same synthetic fixtures as
``crates/headroom-core/tests/code_compressor_numbered_reads.rs``."""

from pathlib import Path

import pytest

from headroom.transforms.code_compressor import (
    CodeAwareCompressor,
    CodeCompressorConfig,
    CodeLanguage,
    _check_tree_sitter_available,
)

# Without the `code` extra the compressor returns every input unchanged with
# syntax_valid=True before reaching the line-number guard, so there is
# nothing here to check.
pytestmark = pytest.mark.skipif(
    not _check_tree_sitter_available(),
    reason="tree-sitter not installed (pip install headroom-ai[code])",
)

FIXTURE_DIR = Path(__file__).parent / "parity" / "code_compressor_numbered_reads"
FIXTURES = sorted(FIXTURE_DIR.glob("*.txt"))


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_numbered_python_read_is_returned_unchanged(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    compressor = CodeAwareCompressor(
        CodeCompressorConfig(enable_ccr=False, fallback_to_kompress=False)
    )
    for language in ("python", None):
        result = compressor.compress(text, language=language)
        assert result.compressed == text
        if language or result.language is CodeLanguage.PYTHON:
            assert not result.syntax_valid


def test_mixed_numbered_read_autodetects_as_python_and_is_declined() -> None:
    text = (FIXTURE_DIR / "mixed_numbered_with_excerpt.txt").read_text(encoding="utf-8")
    compressor = CodeAwareCompressor(
        CodeCompressorConfig(enable_ccr=False, fallback_to_kompress=False)
    )
    result = compressor.compress(text)
    assert result.language is CodeLanguage.PYTHON
    assert not result.syntax_valid
    assert result.compressed == text


def test_fixture_set_is_present() -> None:
    assert len(FIXTURES) >= 10
