"""Line-numbered views of source code must not route to Kompress.

``Read``, ``cat -n``, ``nl -ba`` and ``grep -n`` prefix each line with a line
number. That prefix hid the code from the detector, so a docstring-heavy code
view read as PLAIN_TEXT and went to Kompress, whose word-dropping corrupts code.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from headroom.transforms import content_router
from headroom.transforms.content_detector import DetectionResult
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    ContentRouterConfig,
)

_CODE = '''def resolve(self, name: str) -> Path:
    """Resolve a settings name to a path under the root.

    The name may be relative; absolute names are rejected because the loader
    must never read outside its root directory. Callers that need to read a
    file elsewhere should construct a separate loader for that directory.
    """
    # Reject absolute paths early so the error message names the input.
    if name.startswith("/"):
        raise ValueError(f"absolute settings name not allowed: {name}")
    return self.root / name


def describe(self) -> str:
    """Return a short human readable description of this loader."""
    return f"loader at {self.root}"
'''

_MARKDOWN = """# Settings guide

This document explains how the settings loader works and why it exists.
The loader reads a file from disk and parses it into a dictionary that the
rest of the application uses at startup.

## Usage

Call the load function with a path. If the file is empty the loader raises an
error so that misconfiguration is caught early rather than at request time.
Most deployments keep the file next to the binary and never edit it by hand.
"""

_MARKDOWN_WITH_EXAMPLES = (
    _MARKDOWN + "\n## Example\n\nA typical caller looks like this:\n\n```python\n" + _CODE + "```\n"
)

_PYTEST = """============================= test session starts ==============================
platform linux -- Python 3.12.1, pytest-8.3.2, pluggy-1.5.0
collected 42 items

tests/test_loader.py ....................F.....                          [ 61%]
tests/test_parser.py ................                                    [100%]

=================================== FAILURES ===================================
    def test_empty_file():
>       assert load("x") == {}
E       ValueError: empty settings file

tests/test_loader.py:21: ValueError
FAILED tests/test_loader.py::test_empty_file - ValueError: empty settings file
========================= 1 failed, 41 passed in 0.52s =========================
"""

_LOG = "\n".join(
    f"2026-01-0{d} 12:00:0{d} INFO worker started job {d} for queue default and finished"
    for d in range(1, 9)
)

_KOMPRESS_ROUTES = {CompressionStrategy.TEXT, CompressionStrategy.KOMPRESS}


def _numbered(text: str, sep: str, start: int = 1040) -> str:
    return "\n".join(f"{n:>6}{sep}{line}" for n, line in enumerate(text.splitlines(), start))


@pytest.fixture(params=["python", "rust"])
def router(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> ContentRouter:
    if request.param == "rust" and importlib.util.find_spec("headroom._core") is None:
        pytest.skip("native detector not built")
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", request.param)
    return ContentRouter(ContentRouterConfig())


@pytest.mark.parametrize(
    "view",
    [
        _numbered(_CODE, "→"),  # Claude Code Read
        _numbered(_CODE, "\t"),  # cat -n / nl -ba
        "\n".join(f"{n}:{line}" for n, line in enumerate(_CODE.splitlines(), 1)),  # rg -n FILE
    ],
    ids=["read_arrow", "cat_n", "rg_n_single_file"],
)
def test_numbered_code_view_does_not_route_to_kompress(router: ContentRouter, view: str) -> None:
    assert router._determine_strategy(view) not in _KOMPRESS_ROUTES


def test_partial_read_starting_at_a_docstring_fence_stays_code(router: ContentRouter) -> None:
    # A read of lines 63-90 that begins at the closing ``` of a docstring example.
    excerpt = '    ```\n    """\n\n' + _CODE
    assert router._determine_strategy(_numbered(excerpt, "→", start=63)) not in _KOMPRESS_ROUTES


def test_partial_read_ending_inside_a_docstring_log_example_stays_code(
    router: ContentRouter,
) -> None:
    log = "\n".join(
        f"        2026-12-11 18:26:{n:02d} worker 1: completed queued job {2400 + n} in 101 ms"
        for n in range(29)
    )
    excerpt = (
        _CODE
        + '\n\ndef run(self) -> None:\n    """Run queued jobs. Output looks like:\n\n    ```text\n'
        + log
    )
    assert router._determine_strategy(_numbered(excerpt, "→")) not in _KOMPRESS_ROUTES


_LOG_LINES = "\n".join(
    f"2026-12-11 18:26:{n:02d} worker 1: completed queued job {2400 + n} in 101 ms"
    for n in range(29)
)


@pytest.mark.parametrize(
    ("opener", "closer"),
    [("```", "```"), ("````text", "````"), ("```text", "`````")],
    ids=["bare_fences", "four_backticks", "longer_closer"],
)
def test_whole_file_with_docstring_example_before_code_stays_code(
    router: ContentRouter, opener: str, closer: str
) -> None:
    module = (
        f'"""Job loader.\n\nExample output:\n\n{opener}\n{_LOG_LINES}\n{closer}\n"""\n\n' + _CODE
    )
    assert router._determine_strategy(_numbered(module, "\t", start=1)) not in _KOMPRESS_ROUTES


def test_grep_hits_in_code_files_do_not_route_to_kompress(router: ContentRouter) -> None:
    hits = "\n".join(
        f"src/pkg/loader.py:{n}:{line}"
        for n, line in enumerate(_CODE.splitlines(), 1)
        if line.strip()
    )
    assert router._determine_strategy(hits) not in _KOMPRESS_ROUTES


@pytest.mark.parametrize(
    "text",
    [
        _numbered(_MARKDOWN, "\t"),
        _numbered(_MARKDOWN, "→"),
        _numbered(_MARKDOWN_WITH_EXAMPLES, "\t"),  # code only inside fenced examples
        _numbered(
            _MARKDOWN_WITH_EXAMPLES.rsplit("```", 1)[0], "\t"
        ),  # read stops inside the example
    ],
    ids=[
        "cat_n_markdown",
        "read_arrow_markdown",
        "markdown_with_fenced_code",
        "markdown_read_ending_inside_fence",
    ],
)
def test_numbered_prose_view_still_routes_to_kompress(router: ContentRouter, text: str) -> None:
    assert router._determine_strategy(text) is CompressionStrategy.TEXT


def test_fence_inside_a_string_literal_does_not_hide_code(router: ContentRouter) -> None:
    module = f'EXAMPLE_OUTPUT = """```text\n{_LOG_LINES}\n```\n"""\n\n' + _CODE
    assert router._determine_strategy(_numbered(module, "\t", start=1)) not in _KOMPRESS_ROUTES


@pytest.mark.parametrize(
    "strings",
    [
        f'EXAMPLE_OUTPUT = """```text\n{_LOG_LINES}\n```\n"""\n\n',
        "FENCE = \"```\"\nTILDES = '~~~'\n\n",  # whole fence strings on one line
        f'EXAMPLE = """```text title="run.log"\n{_LOG_LINES}\n```\n"""\n\n',  # quoted attribute
        f'# Output starts with "```text".\nLOG = """\n{_LOG_LINES}\n```\n"""\n\n',  # in a comment
        f'MARK = "```"; EXAMPLE = """```text\n{_LOG_LINES}\n```\n"""\n\n',  # two on one line
    ],
    ids=[
        "multi_line_example",
        "one_line_fence_strings",
        "quoted_fence_attribute",
        "fence_in_a_comment",
        "closed_string_before_opener",
    ],
)
def test_fence_in_a_string_literal_after_a_header_comment_does_not_hide_code(
    router: ContentRouter, strings: str
) -> None:
    # A licence header ("# ..." then a blank line) looks like a Markdown heading,
    # so the string's fences must be told apart from Markdown fences up front.
    module = "# Copyright 2026 Example Corp. All rights reserved.\n\n" + strings + _CODE
    assert router._determine_strategy(_numbered(module, "\t", start=1)) not in _KOMPRESS_ROUTES


def test_code_on_both_sides_of_a_string_fenced_example_stays_code(router: ContentRouter) -> None:
    # Each side of the example is too short to count as code alone.
    module = (
        f'import os\nimport sys\nEXAMPLE = """```text\n{_LOG_LINES}\n```"""\n'
        "def run():\n    return os.getcwd()\n"
    )
    assert router._determine_strategy(_numbered(module, "\t", start=1)) not in _KOMPRESS_ROUTES


def test_plain_nl_source_with_many_blank_lines_stays_code(router: ContentRouter) -> None:
    # Plain `nl` leaves blank lines unnumbered; they must not crowd the code out
    # of the detector's sample.
    prose = [f"# Note {i}: this module loads settings and checks them early." for i in range(45)]
    source = "\n\n".join(prose + (_CODE * 4).splitlines())
    n, rows = 0, []
    for line in source.splitlines():
        if line.strip():
            n += 1
            rows.append(f"{n:>6}\t{line}")
        else:
            rows.append("")
    assert router._determine_strategy("\n".join(rows)) not in _KOMPRESS_ROUTES


def test_blank_rows_that_keep_a_sparse_code_view_above_the_cutoff_count(
    router: ContentRouter,
) -> None:
    # 4 code lines among 78 non-blank rows in the detector's 100-row sample score
    # just above its cutoff; dropping the blanks pulls in prose and dips below it.
    vocab = (
        "worker batch waits records long step queue settings loader checks early "
        "slow retry later because files reach disk before morning everyone notices"
    ).split()
    prose = [
        " ".join(vocab[(i * 7 + k * k * 3) % len(vocab)] for k in range(3 + (i * 5) % 8))
        for i in range(104)
    ]
    window = [f"def step_{i}(self):" for i in range(4)] + prose[:74] + [""] * 22
    view = _numbered("\n".join(window + prose[74:]), "→", start=201)
    assert router._determine_strategy(view) not in _KOMPRESS_ROUTES


def test_whole_markdown_file_with_bare_fenced_example_stays_text(router: ContentRouter) -> None:
    guide = _MARKDOWN + "\n## Example\n\n```\n" + _CODE + "```\n\nThat is all there is to it.\n"
    assert router._determine_strategy(_numbered(guide, "\t", start=1)) is CompressionStrategy.TEXT


def test_plain_nl_markdown_with_unnumbered_blank_lines_stays_text(router: ContentRouter) -> None:
    guide = _MARKDOWN + "\n## Example\n\n```\n" + _CODE + "```\n\nThat is all there is to it.\n"
    n = 0
    rows = []
    for line in guide.splitlines():
        if line.strip():
            n += 1
            rows.append(f"{n:>6}\t{line}")
        else:
            rows.append("")  # plain `nl` leaves blank lines unnumbered
    assert router._determine_strategy("\n".join(rows)) is CompressionStrategy.TEXT


def test_huge_numeric_prefix_does_not_raise(router: ContentRouter) -> None:
    report = (
        "1" * 4301
        + ": Batch reference recorded by the reporting service.\n"
        + "This is a plain text status report about completed work.\n"
        + "The queue will be checked again after the next scheduled update."
    )
    assert router._determine_strategy(report) is CompressionStrategy.TEXT


def test_non_ascii_digit_prefixes_on_a_whole_markdown_file_stay_text(
    router: ContentRouter,
) -> None:
    guide = _MARKDOWN + "\n## Example\n\n```\n" + _CODE + "```\n\nThat is all there is to it.\n"
    arabic = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    view = "\n".join(
        f"{str(n).translate(arabic):>6}\t{line}" for n, line in enumerate(guide.splitlines(), 1)
    )
    assert router._determine_strategy(view) is CompressionStrategy.TEXT


def test_large_numbered_prose_report_bounds_detector_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    calls = 0
    detect = content_router._regex_detect_content_type

    def counting_detect(content: str) -> DetectionResult:
        nonlocal calls
        calls += 1
        return detect(content)

    monkeypatch.setattr(content_router, "_regex_detect_content_type", counting_detect)
    block = (
        "```text\n"
        "The nightly batch finished and every record reached the archive.\n"
        "Nobody needs to rerun anything before the weekly review meeting.\n"
        "The next report will follow after tomorrow's scheduled update.\n"
        "```\n"
    )
    report = "This report summarizes the batches completed this week.\n\n" + block * 1000
    assert (
        ContentRouter(ContentRouterConfig())._determine_strategy(_numbered(report, "\t", start=1))
        is CompressionStrategy.TEXT
    )
    assert calls <= 16


def test_source_after_more_than_four_long_examples_stays_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    prose = "".join(
        f"Step {i} copies the nightly archive into the reporting area again.\n" for i in range(12)
    )
    example = "```text\n" + prose + "```\n"
    module = (
        '"""Archive helpers.\n\n'
        + example * 3
        + '"""\n\n'
        + 'USAGE = """```text\n'
        + prose
        + '```"""\n\n'
        + "import os\n"
        + "import sys\n"
        + "from pathlib import Path\n\n"
        + "def archive_root() -> Path:\n"
        + "    return Path(os.environ.get('ARCHIVE', sys.prefix))\n"
    )
    view = _numbered(module, "\t", start=1)
    strategy = ContentRouter(ContentRouterConfig())._determine_strategy(view)
    assert strategy not in _KOMPRESS_ROUTES


_ARCHIVE_NOTE = (
    "from the archive we copied the nightly records.\n"
    "Every record reached the reporting area.\n"
    "The next report will arrive tomorrow.\n"
)
_ARCHIVE_INTRO = "This report summarizes the batches completed this week.\n\n"
_ARCHIVE_SOURCE = (
    "import os\n"
    "import sys\n"
    "from pathlib import Path\n\n"
    "def archive_root() -> Path:\n"
    "    return Path(os.environ.get('ARCHIVE', sys.prefix))\n"
)


def _fenced(body: str, opener: str = "```text", closer: str = "```") -> str:
    return f"{opener}\n{body}{closer}\n"


def _long_examples_then_source() -> str:
    prose = "".join(
        f"Step {i} copies the nightly archive into the reporting area again.\n" for i in range(12)
    )
    example = _fenced(prose)
    return (
        '"""Archive helpers.\n\n'
        + example * 3
        + '"""\n\n'
        + 'USAGE = """```text\n'
        + prose
        + '```"""\n\n'
        + _ARCHIVE_SOURCE
    )


@pytest.mark.parametrize(
    ("text", "is_code"),
    [
        (_ARCHIVE_INTRO + _fenced(_ARCHIVE_NOTE) * 4, False),
        (_ARCHIVE_INTRO + _fenced(_ARCHIVE_NOTE) * 5, False),
        (_ARCHIVE_INTRO + _fenced(_ARCHIVE_NOTE) * 9, False),
        (_ARCHIVE_INTRO + _fenced(_ARCHIVE_NOTE, "```md") * 6, False),
        (_ARCHIVE_INTRO + _fenced(_ARCHIVE_NOTE, "```") * 6, False),
        (_ARCHIVE_INTRO + _fenced(_ARCHIVE_NOTE, "~~~text", "~~~") * 6, False),
        (_ARCHIVE_INTRO + _fenced("import duties were filed today.\n" + _ARCHIVE_NOTE) * 6, False),
        (_long_examples_then_source(), True),
        ('"""Archive notes.\n\n' + _fenced(_ARCHIVE_NOTE) * 6 + '"""\n\n' + _ARCHIVE_SOURCE, True),
        ("".join(f'TAG_{i} = "```"\n' + _ARCHIVE_SOURCE for i in range(6)), True),
    ],
    ids=[
        "four_text_blocks",
        "five_text_blocks",
        "nine_text_blocks",
        "md_tagged_blocks",
        "bare_blocks",
        "tilde_blocks",
        "two_keyword_lines_per_block",
        "source_after_four_long_examples",
        "source_after_six_keyword_examples",
        "source_split_by_string_fences",
    ],
)
def test_keyword_like_prose_lines_do_not_make_fenced_prose_code(
    monkeypatch: pytest.MonkeyPatch, text: str, is_code: bool
) -> None:
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    view = _numbered(text, "\t", start=1)
    strategy = ContentRouter(ContentRouterConfig())._determine_strategy(view)
    assert (strategy not in _KOMPRESS_ROUTES) is is_code


@pytest.mark.parametrize("text", [_PYTEST, _LOG], ids=["pytest", "log"])
def test_command_output_routing_is_unchanged(router: ContentRouter, text: str) -> None:
    assert router._determine_strategy(text) is CompressionStrategy.LOG


_SHARED_CASES = json.loads(
    (Path(__file__).parent / "parity" / "code_view_routing" / "cases.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("case", _SHARED_CASES, ids=lambda case: case["id"])
def test_shared_cases_match_the_rust_live_zone(
    monkeypatch: pytest.MonkeyPatch, case: dict[str, Any]
) -> None:
    # crates/headroom-core/tests/live_zone_numbered_code.rs checks the same cases.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    view = content_router._try_detect_code_view(case["text"])
    assert (view is not None) is case["is_code_view"]
