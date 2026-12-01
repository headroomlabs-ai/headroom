"""Line-numbered (``cat -n``-style) Read outputs of Python source are not
Python: the compressor returns them unchanged. Same synthetic fixtures as
``crates/headroom-core/tests/code_compressor_numbered_reads.rs``."""

from pathlib import Path

import pytest

from headroom.transforms.code_compressor import CodeAwareCompressor, CodeCompressorConfig

FIXTURES = sorted(
    (Path(__file__).parent / "parity" / "code_compressor_numbered_reads").glob("*.txt")
)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_numbered_python_read_is_returned_unchanged(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    compressor = CodeAwareCompressor(
        CodeCompressorConfig(enable_ccr=False, fallback_to_kompress=False)
    )
    for language in ("python", None):
        assert compressor.compress(text, language=language).compressed == text


def test_fixture_set_is_present() -> None:
    assert len(FIXTURES) >= 9
