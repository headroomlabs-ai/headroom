"""Lossless folds on output whose lines end in ``\\r\\n``.

Output that passes through a PowerShell pipeline stage (``git diff |
Select-Object -First 200``, ``Get-ChildItem -Name``, ``Get-Content``) reaches the
proxy with every line ending in ``\\r\\n``: Claude Code's PowerShell tool sends
it that way. The folds match whole lines, so a trailing ``\\r`` kept the
path-listing and diff folds from matching any line.
"""

from __future__ import annotations

import runpy
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from headroom.exceptions import CompressionError
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
from headroom.transforms.lossless_compaction import (
    compact_lossless,
    expand_runs,
    path_unheading,
    search_dir_unheading,
    search_unheading,
    unfold_repeated_blocks,
)


def _crlf(text: str) -> str:
    return text.replace("\n", "\r\n")


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n")


def _fixture(name: str, ending: Callable[[str], str]) -> str:
    path = Path(__file__).parent / "fixtures" / name
    return ending(path.read_text(encoding="utf-8").replace("\r\n", "\n"))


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
    assert path_unheading(out, len(crlf)) == crlf


def test_crlf_listing_without_a_final_newline_round_trips() -> None:
    crlf = _crlf(LISTING).removesuffix("\r\n")

    out = compact_lossless(crlf, "paths")

    assert len(out) < len(crlf) * 0.7
    assert not out.endswith("\n")
    assert path_unheading(out, len(crlf)) == crlf


def test_crlf_windows_listing_folds_with_backslash_separators() -> None:
    crlf = _crlf(WINDOWS_LISTING)

    out = compact_lossless(crlf, "paths", listing=True)

    assert len(out) < len(crlf) * 0.7
    assert path_unheading(out, len(crlf), backslash=True) == crlf


@pytest.mark.parametrize("final_newline", [True, False])
def test_crlf_listing_decode_is_bounded_by_its_crlf_length(final_newline: bool) -> None:
    crlf = _crlf(LISTING) if final_newline else _crlf(LISTING).removesuffix("\r\n")
    out = compact_lossless(crlf, "paths")

    assert path_unheading(out, len(crlf)) == crlf
    with pytest.raises(CompressionError):
        path_unheading(out, len(crlf) - 1)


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


@pytest.mark.parametrize(
    ("kind", "text", "inverse"),
    [
        ("log", "INFO ready\n" * 20 + "done\n", expand_runs),
        ("text", "a\n" + "\n" * 60 + "b\n", expand_runs),
        (
            "config",
            "[x]\nkey = 1\nother = 2\n" * 6,
            lambda t: expand_runs(unfold_repeated_blocks(t)),
        ),
        ("search", GREP, lambda t: search_unheading(t, clocks=True)),
        (
            "search",
            "".join(f"src/pkg/mod{i}.py:3:import os\n" for i in range(15)),
            search_dir_unheading,
        ),
    ],
    ids=["log", "text", "config", "search-file", "search-dir"],
)
def test_other_crlf_folds_decode_with_their_inverse(
    kind: str, text: str, inverse: Callable[[str], str]
) -> None:
    # These folds already folded "\r\n" text before the mapping; they keep
    # that output, which their inverses read as it is.
    crlf = _crlf(text)

    out = compact_lossless(crlf, kind)

    assert len(out) < len(crlf)
    assert inverse(out) == crlf


# Real ``git diff --binary`` output: a text file, then a binary one.
BINARY_DIFF = (
    "diff --git a/a.txt b/a.txt\nindex 814f4a4..879de50 100644\n--- a/a.txt\n+++ b/a.txt\n"
    "@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n"
    "diff --git a/icon.bin b/icon.bin\n"
    "index eaf36c1daccfdf325514461cd1a2ffbc139b5464..25c6f6fd98066d1ece1821e84b8113ea114b3650 100644\n"
    "GIT binary patch\nliteral 4\nLcmZQ(Vq^dS02lxV\n\nliteral 4\nLcmZQzWMT#Y01f~L\n\n"
)
# ``git diff --full-index`` of a binary file: git apply takes the new blob
# from the object store by the ID on the index line.
FULL_INDEX_BINARY_DIFF = (
    "diff --git a/icon.bin b/icon.bin\n"
    "index eaf36c1daccfdf325514461cd1a2ffbc139b5464..25c6f6fd98066d1ece1821e84b8113ea114b3650 100644\n"
    "Binary files a/icon.bin and b/icon.bin differ\n"
)
# A ``git format-patch`` series: a pure rename, then a commit whose message
# quotes a diff header. The message runs from the ``From`` line to ``---``.
FORMAT_PATCH = (
    "From 1b6565bdcbbf8bddfe7308500a65015a62b2b9f0 Mon Sep 17 00:00:00 2001\n"
    "From: p <p@p>\nDate: Thu, 1 Jan 2026 00:00:00 +0000\nSubject: [PATCH 1/2] Rename a to b\n\n"
    "---\n a.txt => b.txt | 0\n 1 file changed, 0 insertions(+), 0 deletions(-)\n"
    " rename a.txt => b.txt (100%)\n\n"
    "diff --git a/a.txt b/b.txt\nsimilarity index 100%\nrename from a.txt\nrename to b.txt\n\n"
    "From 9090febe58c8e541cdd6b4e58eb53a7bf3eb6205 Mon Sep 17 00:00:00 2001\n"
    "From: p <p@p>\nDate: Thu, 1 Jan 2026 00:00:00 +0000\nSubject: [PATCH 2/2] Explain the header\n\n"
    "The old patch started with\n\n"
    "diff --git a/example b/example\nindex 0123abc..def4567 100644\n--- a/example\n+++ b/example\n\n"
    "and nothing else.\n---\n"
    " b.txt | 2 +-\n 1 file changed, 1 insertion(+), 1 deletion(-)\n\n"
    "diff --git a/b.txt b/b.txt\nindex 814f4a4..879de50 100644\n--- a/b.txt\n+++ b/b.txt\n"
    "@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n"
)
# ``git log -p --reverse --format=%B``: a pure rename, whose header has no index
# line, then a commit whose message quotes an index line, the file lines and a
# hunk line, but no ``diff --git`` line.
LOG_PATCH = (
    "Rename a to b\n\n\n"
    "diff --git a/a.txt b/b.txt\nsimilarity index 100%\nrename from a.txt\nrename to b.txt\n"
    "Explain the header\n\nThe old patch read\n"
    "index 0123abc..def4567 100644\n--- a/example\n+++ b/example\n@@ -1 +1 @@\n\n\n"
    "diff --git a/b.txt b/b.txt\nindex 814f4a4..879de50 100644\n--- a/b.txt\n+++ b/b.txt\n"
    "@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n"
)


@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_binary_files_keep_their_index_line(ending: Callable[[str], str]) -> None:
    # git apply refuses a binary patch without its full index line.
    diff = ending(BINARY_DIFF)

    out = compact_lossless(diff, "diff")

    assert out == diff.replace(ending("index 814f4a4..879de50 100644\n"), "")
    full_index = ending(FULL_INDEX_BINARY_DIFF)
    assert compact_lossless(full_index, "diff") == full_index


@pytest.mark.parametrize("patch", [FORMAT_PATCH, LOG_PATCH], ids=["format-patch", "log"])
@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_index_line_in_a_commit_message_stays(patch: str, ending: Callable[[str], str]) -> None:
    patch = ending(patch)

    out = compact_lossless(patch, "diff")

    assert out == patch.replace(ending("index 814f4a4..879de50 100644\n"), "")


def test_binary_only_fixture_is_what_its_script_records() -> None:
    script = Path(__file__).parents[1] / "scripts" / "record_binary_diff_fixture.py"

    assert runpy.run_path(str(script))["record"]() == _fixture("git_diff_binary_only.patch", _lf)


@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_binary_only_diff_passes_the_router_whole(ending: Callable[[str], str]) -> None:
    # Real ``git diff --binary`` of one file, over the diff compressor's 50-line
    # floor. It keeps its index line, so no lossless fold shrinks it, and the
    # diff compressor would drop its payload and its index line.
    patch = _fixture("git_diff_binary_only.patch", ending)
    # The same for ``git diff --full-index`` of twenty binary files.
    listed = ending(
        "".join(
            f"diff --git a/icons/{i}.png b/icons/{i}.png\n"
            f"index {i:040x}..{i + 100:040x} 100644\n"
            f"Binary files a/icons/{i}.png and b/icons/{i}.png differ\n"
            for i in range(20)
        )
    )
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))

    for diff in (patch, listed):
        assert diff.count("\n") >= 50
        assert compact_lossless(diff, "diff") == diff
        assert router.compress(diff).compressed == diff


@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_irreversible_delete_diff_passes_the_router_whole(
    ending: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real ``git diff --cached --irreversible-delete --full-index`` of 21 nonempty
    # files: 63 lines, no hunks. Each index line holds the only ID of a deleted
    # file, so no fold shrinks it, and the diff compressor would drop every ID
    # and the 21st file.
    diff = _fixture("git_diff_irreversible_delete.patch", ending)
    lines = diff.splitlines()
    paths = [line.split(" b/")[1] for line in lines if line.startswith("diff --git ")]
    ids = [line[6:46] for line in lines if line.startswith("index ")]
    router = ContentRouter(ContentRouterConfig(enable_kompress=False, ccr_inject_marker=False))

    assert (len(lines), len(set(paths)), len(set(ids))) == (63, 21, 21)
    assert compact_lossless(diff, "diff") == diff
    out = router.compress(diff).compressed
    assert [p for p in paths if p not in out] == [] and [i for i in ids if i not in out] == []
    assert out == diff
    # A diff with text hunks still goes to the diff compressor when nothing folds.
    monkeypatch.setenv("HEADROOM_LOSSLESS_COMPACTION", "0")
    hunks = ending(_diff())
    assert router.compress(hunks).compressed != hunks


@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_short_binary_diff_keeps_its_long_paths(ending: Callable[[str], str]) -> None:
    # Real ``git diff --full-index`` of three binary assets at 191-character paths:
    # nine lines, under the diff compressor's floor, six of them long enough for
    # dense-line elision to cut.
    diff = _fixture("git_diff_binary_long_paths.patch", ending)

    result = ContentRouter(ContentRouterConfig(enable_kompress=False)).compress(diff)

    assert result.compressed == diff


@pytest.mark.parametrize("name", ["git_format_patch_no_stat.patch", "git_format_patch_stat.patch"])
@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_format_patch_stays_lossless_through_the_router(
    name: str, ending: Callable[[str], str]
) -> None:
    # Real ``git format-patch -2`` series: twelve edits to one file, then a commit
    # that adds a file and whose message quotes a diff header. With ``--no-stat``
    # no ``---`` line ends either message; with the stat, the second message also
    # has a ``---`` rule line before the quote. Only the real headers' index lines
    # go; were nothing folded, the diff compressor's ten-hunk cap would drop two
    # of the edits.
    patch = _fixture(name, ending)
    real_index = ("index f7e1f36..7ce239b 100644", "index 0000000..879de50")
    folded = "".join(
        line for line in patch.splitlines(keepends=True) if not line.startswith(real_index)
    )

    assert patch.count("\n@@ ") == 13
    assert compact_lossless(patch, "diff") == folded
    result = ContentRouter(ContentRouterConfig(enable_kompress=False)).compress(patch)
    assert result.compressed == folded


@pytest.mark.parametrize(
    ("change", "ids"), [("new", "0000000..e69de29"), ("deleted", "e69de29..0000000")]
)
@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_empty_file_diff_stays_lossless_through_the_router(
    change: str, ids: str, ending: Callable[[str], str], tmp_path: Path
) -> None:
    # ``git diff --cached`` after adding (or deleting) 21 empty files, byte for
    # byte: an index line and no hunk for each. Its 63 lines are over the diff
    # compressor's 50-line floor and its 21 files over its 20-file cap.
    paths = sorted(f"pkg{i}/__init__.py" for i in range(1, 22))
    diff = ending(
        "".join(f"diff --git a/{p} b/{p}\n{change} file mode 100644\nindex {ids}\n" for p in paths)
    )
    folded = "".join(
        line for line in diff.splitlines(keepends=True) if not line.startswith("index ")
    )

    assert compact_lossless(diff, "diff") == folded
    result = ContentRouter(ContentRouterConfig(enable_kompress=False)).compress(diff)
    assert result.compressed == folded

    # git apply still adds (or deletes) every file from the routed diff.
    git = [
        "git",
        "-c",
        "core.autocrlf=false",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
    ]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
    if change == "deleted":
        for p in paths:
            (tmp_path / p).parent.mkdir()
            (tmp_path / p).touch()
        subprocess.run([*git, "add", "."], cwd=tmp_path, check=True)
    patch = _lf(result.compressed).encode()
    subprocess.run([*git, "apply", "--index"], cwd=tmp_path, check=True, input=patch)
    listed = subprocess.run(
        [*git, "ls-files"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.split()
    assert listed == ([] if change == "deleted" else paths)


@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_empty_file_before_the_format_patch_signature_drops_its_index_line(
    ending: Callable[[str], str],
) -> None:
    # Real ``git format-patch -1 --stdout`` of a commit that adds an empty file:
    # the ``-- `` signature line follows its index line.
    patch = ending(
        "From 3102fdb4ef57ad942bdd79e18c79bf50ca2ad63c Mon Sep 17 00:00:00 2001\n"
        "From: p <p@p>\nDate: Thu, 1 Jan 2026 00:00:00 +0000\nSubject: [PATCH] Add an empty file\n\n"
        "---\n empty.txt | 0\n 1 file changed, 0 insertions(+), 0 deletions(-)\n"
        " create mode 100644 empty.txt\n\n"
        "diff --git a/empty.txt b/empty.txt\nnew file mode 100644\nindex 0000000..e69de29\n"
        "-- \n2.55.0.windows.2\n\n"
    )

    assert compact_lossless(patch, "diff") == patch.replace(ending("index 0000000..e69de29\n"), "")


_Z40, _Z64 = "0" * 40, "0" * 64
_SHA1_EMPTY = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
_SHA256_EMPTY = "473a0f4c3be8a93681a267e3b1e9a7dcda1185436fe141f7749120a303721813"
# Hunkless file headers: the mode and index lines git prints, with nothing after
# the index line. Only an empty file's goes: its ID is git's empty blob (SHA-1 or
# SHA-256, short or --full-index), which names no content. The others hold the
# only IDs of content the diff doesn't show.
HUNKLESS = {
    "empty-added": ("new file mode 100644", "0000000..e69de29", True),
    "empty-deleted": ("deleted file mode 100644", "e69de29..0000000", True),
    "empty-added-full-index": ("new file mode 100644", f"{_Z40}..{_SHA1_EMPTY}", True),
    "empty-deleted-full-index": ("deleted file mode 100644", f"{_SHA1_EMPTY}..{_Z40}", True),
    "empty-added-sha256": ("new file mode 100644", "0000000..473a0f4", True),
    "empty-deleted-sha256-full-index": (
        "deleted file mode 100644",
        f"{_SHA256_EMPTY}..{_Z64}",
        True,
    ),
    # git diff --irreversible-delete of a nonempty file.
    "irreversible-delete": ("deleted file mode 100644", "ff3c586..0000000", False),
    "irreversible-delete-full-index": (
        "deleted file mode 100644",
        f"ff3c5865d209c21e8a2d34e1c2b2926e778147f5..{_Z40}",
        False,
    ),
    # A text file emptied, cut off before its hunk: the old ID names the content.
    "emptied-cut": (None, "ff3c586..e69de29 100644", False),
    # A binary file added, then a modified one, each cut off before its body.
    "binary-added-cut": ("new file mode 100644", "0000000..f9e371f", False),
    "binary-cut-full-index": (
        None,
        "eaf36c1daccfdf325514461cd1a2ffbc139b5464..25c6f6fd98066d1ece1821e84b8113ea114b3650 100644",
        False,
    ),
}


@pytest.mark.parametrize(("mode", "ids", "dropped"), HUNKLESS.values(), ids=HUNKLESS.keys())
@pytest.mark.parametrize("ending", [_lf, _crlf])
def test_hunkless_index_line_goes_only_for_an_empty_file(
    mode: str | None, ids: str, dropped: bool, ending: Callable[[str], str]
) -> None:
    index = ending(f"index {ids}\n")
    header = ending("diff --git a/f b/f\n" + (f"{mode}\n" if mode else "")) + index

    assert compact_lossless(header, "diff") == (header.replace(index, "") if dropped else header)
    # The same header quoted in a commit message, with message text after it.
    quoted = header + ending("\nThe header above shows the change.\n")
    assert compact_lossless(quoted, "diff") == quoted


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

    assert compact_lossless(content, "diff") == content
    assert path_unheading(content) == content
