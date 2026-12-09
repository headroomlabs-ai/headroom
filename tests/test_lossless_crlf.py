"""Lossless folds on output whose lines end in ``\\r\\n``.

Output that passes through a PowerShell pipeline stage (``git diff |
Select-Object -First 200``, ``Get-ChildItem -Name``, ``Get-Content``) reaches the
proxy with every line ending in ``\\r\\n``: Claude Code's PowerShell tool sends
it that way. The folds match whole lines, so a trailing ``\\r`` kept the
path-listing and diff folds from matching any line.
"""

from __future__ import annotations

from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
from headroom.transforms.lossless_compaction import (
    compact_lossless,
    path_unheading,
    search_unheading,
)


def _crlf(text: str) -> str:
    return text.replace("\n", "\r\n")


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n")


LISTING = "".join(f"crates/headroom-core/src/pkg{i // 20}/mod_{i}.rs\n" for i in range(100))
WINDOWS_LISTING = "".join(f"src\\pkg{i // 20}\\mod_{i}.py\n" for i in range(100))
GREP = "".join(f"src/app/views.py:{i}:    render(request, 'page_{i}.html')\n" for i in range(60))


def _diff() -> str:
    out = []
    for f in range(12):
        out += [
            f"diff --git a/src/f{f}.py b/src/f{f}.py",
            "index 1234567..89abcde 100644",
            f"--- a/src/f{f}.py",
            f"+++ b/src/f{f}.py",
        ]
        for h in range(3):
            out.append(f"@@ -{h * 40 + 1},7 +{h * 40 + 1},7 @@ def fn_{f}_{h}():")
            out += [f"     context line {k} of hunk {h}" for k in range(3)]
            out += [f"-    old_value_{f}_{h} = {h}", f"+    new_value_{f}_{h} = {h + 1}"]
            out += [f"     trailing context {k}" for k in range(3)]
    return "\n".join(out) + "\n"


def test_crlf_path_listing_folds_like_its_lf_form() -> None:
    crlf = _crlf(LISTING)

    out = compact_lossless(crlf, "paths")

    assert out == _crlf(compact_lossless(LISTING, "paths"))
    assert len(out) < len(crlf) * 0.7
    assert _crlf(path_unheading(_lf(out), len(LISTING))) == crlf


def test_crlf_listing_without_a_final_newline_round_trips() -> None:
    crlf = _crlf(LISTING).removesuffix("\r\n")

    out = compact_lossless(crlf, "paths")

    assert len(out) < len(crlf) * 0.7
    assert not out.endswith("\n")
    assert _crlf(path_unheading(_lf(out), len(_lf(crlf)))) == crlf


def test_crlf_windows_listing_folds_with_backslash_separators() -> None:
    crlf = _crlf(WINDOWS_LISTING)

    out = compact_lossless(crlf, "paths", listing=True)

    assert len(out) < len(crlf) * 0.7
    restored = path_unheading(_lf(out), len(WINDOWS_LISTING), backslash=True)
    assert _crlf(restored) == crlf


def test_crlf_diff_drops_only_its_index_lines() -> None:
    crlf = _crlf(_diff())

    out = compact_lossless(crlf, "diff")

    kept = [line for line in crlf.splitlines(keepends=True) if not line.startswith("index ")]
    assert out == "".join(kept)


def test_crlf_diff_stays_lossless_through_the_router() -> None:
    """On main the CRLF diff missed the fold and went to the lossy DiffCompressor,
    which trimmed context lines and rewrote the hunk headers."""
    crlf = _crlf(_diff())

    result = ContentRouter(ContentRouterConfig(enable_kompress=False)).compress(crlf)

    kept = [line for line in crlf.splitlines(keepends=True) if not line.startswith("index ")]
    assert result.compressed == "".join(kept)


def test_crlf_search_fold_round_trips() -> None:
    crlf = _crlf(GREP)

    out = compact_lossless(crlf, "search")

    assert len(out) < len(crlf)
    assert _crlf(search_unheading(_lf(out), clocks=True)) == crlf


def test_crlf_fold_that_does_not_shrink_returns_the_original() -> None:
    # Folded as "\n" text this saves one character; the heading line it adds
    # takes a "\r" back, so the "\r\n" fold is no smaller and is not used.
    crlf = _crlf("a/x\na/y\n")

    assert compact_lossless(crlf, "paths") == crlf


def test_mixed_line_endings_are_folded_as_they_are() -> None:
    # git diff of a CRLF file outside PowerShell: git's own lines end in "\n",
    # the file's lines in "\r\n". Mapping that back would add "\r" to git's lines.
    mixed = (
        "diff --git a/w.txt b/w.txt\nindex 1111111..2222222 100644\n--- a/w.txt\n+++ b/w.txt\n"
        "@@ -1,2 +1,2 @@\n-old\r\n+new\r\n same\r\n"
    )

    out = compact_lossless(mixed, "diff")

    assert out == mixed.replace("index 1111111..2222222 100644\n", "")


def test_crlf_fold_that_raises_returns_the_original_bytes(monkeypatch) -> None:
    import headroom.transforms.lossless_compaction as lc

    def _boom(_text: str, **_kwargs: object) -> str:
        raise RuntimeError("fold bug")

    monkeypatch.setattr(lc, "path_heading", _boom)
    crlf = _crlf(LISTING)

    assert compact_lossless(crlf, "paths") == crlf


def test_kill_switch_leaves_crlf_text_alone(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_LOSSLESS_COMPACTION", "0")
    crlf = _crlf(LISTING)

    assert compact_lossless(crlf, "paths") == crlf


def test_stacked_carriage_returns_do_not_raise() -> None:
    # Each "\r\n" -> "\n" pass leaves the next "\r" before the newline; the
    # mapping must run once, not once per "\r".
    content = "".join(f"line {i}" + "\r" * 5000 + "\n" for i in range(3))

    assert compact_lossless(content, "text") == content
