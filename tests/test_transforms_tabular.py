"""Tests for tabular-text + spreadsheet compression.

Covers detection (content_detector), the CSV→SmartCrusher bridge
(tabular_ingest), router wiring (content_router), and binary spreadsheet
ingestion (spreadsheet_ingest / compress_spreadsheet).
"""

from __future__ import annotations

import datetime
import importlib.util
import random

import pytest

from headroom.transforms.content_detector import (
    ContentType,
    DetectionResult,
    _is_md_separator,
    _is_whole_markdown_table,
    _looks_like_prose,
    _try_detect_delimited,
    _try_detect_markdown_table,
    detect_content_type,
)
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    ContentRouterConfig,
    _read_output_should_be_protected,
)
from headroom.transforms.tabular_ingest import (
    TabularCompressionResult,
    TabularCompressor,
    parse_csv,
    parse_fixed_width,
    parse_markdown_table,
    parse_tabular,
    to_records,
)

_HAS_OPENPYXL = importlib.util.find_spec("openpyxl") is not None


# Reusable fixtures ----------------------------------------------------------

CSV = "name,age,city\nAlice,30,NYC\nBob,25,LA\nCara,40,SF"
TSV = "id\tval\tnote\n1\ta\tx\n2\tb\ty\n3\tc\tz"
MARKDOWN = "| name | age |\n| --- | --- |\n| Alice | 30 |\n| Bob | 25 |\n| Cara | 40 |"


def _verbose_markdown(rows: int = 40) -> str:
    body = "\n".join(
        f"| user_{i} | {20 + i} | city_{i % 5} | active | engineering |" for i in range(rows)
    )
    return "| name | age | city | status | dept |\n| --- | --- | --- | --- | --- |\n" + body


# Detection ------------------------------------------------------------------


@pytest.mark.parametrize(
    "content,fmt",
    [(CSV, "csv"), (TSV, "csv"), (MARKDOWN, "markdown")],
)
def test_detects_tabular(content: str, fmt: str) -> None:
    result = detect_content_type(content)
    assert result.content_type is ContentType.TABULAR
    assert result.metadata.get("format") == fmt
    assert result.confidence >= 0.6


@pytest.mark.parametrize(
    "content,expected",
    [
        # Search output must not be stolen by tabular.
        (
            "src/main.py:42:def process():\nsrc/util.py:10:import os\nsrc/x.py:5:return 1",
            ContentType.SEARCH_RESULTS,
        ),
        # Build/log output stays a log.
        (
            "2026-01-01 INFO starting\n2026-01-01 WARN slow\n2026-01-01 ERROR boom",
            ContentType.BUILD_OUTPUT,
        ),
        # JSON arrays still go to the JSON path.
        ('[{"a": 1}, {"a": 2}, {"a": 3}]', ContentType.JSON_ARRAY),
        # Prose with incidental commas must NOT be tabular.
        (
            "Hello there, friend.\nThis is a sentence, yes.\nAnother line, ok.",
            ContentType.PLAIN_TEXT,
        ),
    ],
)
def test_does_not_misroute_to_tabular(content: str, expected: ContentType) -> None:
    assert detect_content_type(content).content_type is expected


# Detection: a markdown table inside other content (#4215) -------------------

_PROSE = "\n".join(
    f"Paragraph {i}: this sentence is ordinary prose that an agent needs to read verbatim."
    for i in range(12)
)
_TABLE = (
    "| Step | Owner | Command |\n"
    "|------|-------|---------|\n"
    "| Build | CI | `make build` |\n"
    "| Test | CI | `make test` |\n"
    "| Tag | Maintainer | `git tag vX.Y.Z` |\n"
    "| Publish | Maintainer | `make publish` |"
)
_PIPE_BULLET = "- Create an issue: `tracker new --type=bug|feature|task --priority=2`"
_PIPELESS_TABLE = (
    "Step | Owner | Command\n--- | --- | ---\nBuild | CI | make build\nTest | CI | make test"
)
# `cat` of a doc with a table, plus another command's output in the same result.
_DOC_WITH_TABLE = (
    f"# Release checklist\n\n{_PROSE}\n\n{_TABLE}\n\n{_PIPE_BULLET}\n\n{_PROSE}\n"
    "----\n412 other-command-output.txt\n"
)


@pytest.mark.parametrize(
    "content",
    [
        _DOC_WITH_TABLE,
        f"Results:\n{_TABLE}",
        # A blank line ends the table; a later line with pipes is not a row.
        f"{_TABLE}\n\n{_PIPE_BULLET}",
        # A line with pipes above the table is not its header.
        f"{_PIPE_BULLET}\n{_TABLE}",
        # Nor is text sitting on top of a separator row.
        f"Title\n|---|---|\n{_TABLE}",
        # Past the 50 lines the detector samples.
        f"{_verbose_markdown(60)}\n\nTotal: 60 users",
        # Lines with as many pipe fields as the header, straight after the rows:
        # a list item, a note in another style, a second separator.
        f"{_TABLE}\n{_PIPE_BULLET}",
        f"{_TABLE}\nNote: pick one of bug|feature|task",
        f"{_PIPELESS_TABLE}\n- Next: bug|feature|task",
        f"{_TABLE}\n|---|---|---|\n| Ship | CI | `make ship` |",
    ],
    ids=[
        "doc_with_table",
        "heading_line",
        "pipe_line_after_table",
        "pipe_line_before_table",
        "text_above_a_separator_row",
        "line_after_a_long_table",
        "list_item_right_after_rows",
        "note_without_leading_pipe",
        "list_item_after_pipeless_rows",
        "second_separator_row",
    ],
)
def test_markdown_table_inside_other_content_is_not_tabular(content: str) -> None:
    assert detect_content_type(content).content_type is not ContentType.TABULAR


@pytest.mark.parametrize(
    "content",
    [f"{_TABLE}\n", f"\n\n{_TABLE}\n\n", _TABLE.replace("\n", "\r\n"), _PIPELESS_TABLE],
    ids=["trailing_newline", "surrounding_blank_lines", "crlf", "pipeless"],
)
def test_whole_markdown_table_is_still_tabular(content: str) -> None:
    result = detect_content_type(content)
    assert result.content_type is ContentType.TABULAR
    assert result.metadata.get("format") == "markdown"


_LONG_ROWS = [(f"step_{i}", f"ok_{i}") for i in range(40)]


@pytest.mark.parametrize(
    "content",
    [
        "Name | Value\n--- | ---\n"
        + "\n".join(f"{a} | {b}" for a, b in _LONG_ROWS)
        + "\nImportant: use x | y | DO_NOT_DELETE",
        "| Name | Value |\n| --- | --- |\n"
        + "\n".join(f"| {a} | {b} |" for a, b in _LONG_ROWS)
        + "\n| Important: use x | y | DO_NOT_DELETE |",
        # Splitting on the escaped pipe gives the header's three cells, but the
        # literal `|` would be lost.
        "| Name | Value | Note |\n| --- | --- | --- |\n"
        + "\n".join(f"| {a} | {b} | none |" for a, b in _LONG_ROWS)
        + "\n| `a \\| b` | DO_NOT_DELETE |",
    ],
    ids=["over_width_row_pipeless", "over_width_row_piped", "escaped_pipe"],
)
def test_table_with_a_row_records_cannot_hold_is_kept_whole(content: str) -> None:
    # Not claimed as markdown. Aligned rows may still read as fixed-width, which
    # splits only on whitespace runs and passes ragged rows through.
    assert detect_content_type(content).metadata.get("format") != "markdown"
    result = TabularCompressor().compress(content)
    assert not result.was_modified
    assert result.compressed == content


_KEEP_ROWS = range(40)


@pytest.mark.parametrize(
    "content",
    [
        "| Name | Name |\n| --- | --- |\n"
        + "\n".join(f"| DO_NOT_DELETE_{i} | value_{i} |" for i in _KEEP_ROWS),
        # Equal once the parser strips each cell.
        "| Name |   Name   |\n| --- | --- |\n"
        + "\n".join(f"| DO_NOT_DELETE_{i} | value_{i} |" for i in _KEEP_ROWS),
        "name,name\n" + "\n".join(f"DO_NOT_DELETE_{i},value_{i}" for i in _KEEP_ROWS),
        "name, name \n" + "\n".join(f"DO_NOT_DELETE_{i},value_{i}" for i in _KEEP_ROWS),
    ],
    ids=["markdown", "markdown_whitespace", "csv", "csv_whitespace"],
)
def test_table_with_repeated_headers_is_kept_whole(content: str) -> None:
    # Records key cells by header, so the second column would overwrite the first.
    assert parse_tabular(content) is None
    result = TabularCompressor().compress(content)
    assert not result.was_modified
    assert result.compressed == content


def test_csv_with_markdown_in_a_quoted_field_is_still_csv() -> None:
    rows = "\n".join(f"{i},value_{i}" for i in range(1, 20))
    csv = f'id,notes\n{rows}\n20,"| x | y |\n| --- | --- |\n| foo | bar |"\n21,value_21'
    result = detect_content_type(csv)
    assert result.content_type is ContentType.TABULAR
    assert result.metadata.get("delimiter") == ","
    headers, data, _fmt = parse_tabular(csv)
    assert headers == ["id", "notes"]
    assert len(data) == 21


# Detection: fixed-width command output (#3652) ------------------------------


def _ls_issue_payload() -> str:
    # The exact payload from issue #3652.
    rng = random.Random(1)
    rows = [
        f"-rw-r--r--  1 tejas staff {rng.randint(1000, 99999)} Sep {d} 09:{d:02d} file_{d}.py"
        for d in range(1, 60)
    ]
    return "total 480\n" + "\n".join(rows)


LS_MACOS = (
    "total 64\n"
    "drwxr-xr-x  12 tejas  staff    384 Sep 18 09:01 .\n"
    "drwxr-xr-x   5 tejas  staff    160 Sep 17 11:20 ..\n"
    "-rw-r--r--   1 tejas  staff   1834 Sep 18 09:01 README.md\n"
    "-rw-r--r--   1 tejas  staff  18611 Sep 18 09:01 setup.py\n"
    "drwxr-xr-x   8 tejas  staff    256 Sep 18 09:01 src"
)
KUBECTL = (
    "NAME                     READY   STATUS    RESTARTS   AGE\n"
    "api-7d9f8b6c4-2xkqp      1/1     Running   0          3d\n"
    "api-7d9f8b6c4-9wz7m      1/1     Running   0          3d\n"
    "worker-5c8d7f9b8-lq2vx   1/1     Running   2          5h\n"
    "redis-0                  1/1     Running   0          12d"
)
PS_AUX = (
    "USER       PID %CPU %MEM    VSZ   RSS TTY      STAT START   TIME COMMAND\n"
    "root         1  0.0  0.1 168100 11520 ?        Ss   Sep17   0:04 /sbin/init\n"
    "root         2  0.0  0.0      0     0 ?        S    Sep17   0:00 [kthreadd]\n"
    "tejas     4121  1.2  2.3 912344 190220 pts/0  Sl+  09:01   0:12 python app.py\n"
    "tejas     4188  0.0  0.0  10072  3300 pts/1    R+   09:05   0:00 ps aux"
)
DF_H = (
    "Filesystem      Size  Used Avail Use% Mounted on\n"
    "/dev/nvme0n1p2  468G  201G  244G  46% /\n"
    "tmpfs            16G  1.2M   16G   1% /dev/shm\n"
    "/dev/nvme0n1p1  511M  6.1M  505M   2% /boot/efi\n"
    "tmpfs           3.2G  2.4M  3.2G   1% /run/user/1000"
)


@pytest.mark.parametrize(
    "content",
    [_ls_issue_payload(), LS_MACOS, KUBECTL, PS_AUX, DF_H],
    ids=["ls_issue", "ls_macos", "kubectl", "ps_aux", "df_h"],
)
def test_detects_fixed_width_command_output(content: str) -> None:
    result = detect_content_type(content)
    assert result.content_type is ContentType.TABULAR
    assert result.metadata["format"] == "fixed_width"
    assert result.metadata["columns"] >= 3


@pytest.mark.parametrize(
    "content,expected",
    [
        pytest.param(
            "- first item in the list\n- second item in the list\n- third item in the list\n- fourth item in the list",
            ContentType.PLAIN_TEXT,
            id="bullets",
        ),
        pytest.param(
            "1. install the package\n2. run the proxy\n3. wrap the agent\n4. check the stats",
            ContentType.PLAIN_TEXT,
            id="numbered",
        ),
        pytest.param(
            "SELECT id, name\nFROM users\nWHERE active = 1\nORDER BY name;\n-- comment\nLIMIT 10;",
            ContentType.PLAIN_TEXT,
            id="sql",
        ),
        pytest.param(
            "#define FOO 1\n#define BAR 2\n#define BAZ 3\n#define QUX 4",
            ContentType.PLAIN_TEXT,
            id="c_defines",
        ),
        pytest.param(
            "3aa5012 perf(memory/budget): precompute word sets once\nc81378c fix(grok): preserve xAI model context metadata\nb0c19a2 fix(security): reject unauthenticated public proxy binds\n871bbde fix(proxy): reject Anthropic batch operations on Copilot\na29162b fix(dashboard): separate rolling cache economics by owner",
            ContentType.PLAIN_TEXT,
            id="git_log",
        ),
        pytest.param(
            "Headroom compresses tool output before it reaches the model, which saves\ntokens on long agent sessions. The router picks a compressor per content\ntype, and plain prose goes to Kompress, an ML model that drops words it\npredicts the reader can do without. That is fine for prose and wrong for\nrecords, where every field matters to whatever command runs next, so the\ndetector has to tell the two apart before anything is dropped at all.",
            ContentType.PLAIN_TEXT,
            id="wrapped_prose",
        ),
    ],
)
def test_fixed_width_does_not_claim_non_tables(content: str, expected: ContentType) -> None:
    assert detect_content_type(content).content_type is expected


def test_git_status_is_not_a_rectangular_table() -> None:
    status = (
        "On branch main\nChanges not staged for commit:\n"
        '  (use "git add <file>..." to update what will be committed)\n'
        + "\n".join(f"\tmodified:   src/m_{i}.py" for i in range(10))
    )

    detected = detect_content_type(status)

    assert detected.content_type is ContentType.TABULAR
    assert detected.metadata["format"] == "git_status"
    assert parse_tabular(status) is None


# Detection — edge branches --------------------------------------------------


def test_is_md_separator_needs_two_columns() -> None:
    assert _is_md_separator("| --- | --- |")
    assert not _is_md_separator("| --- |")  # single column is not a separator
    assert not _is_md_separator("| a | b |")  # cells must be dashes


def test_whole_markdown_table_needs_a_piped_header_then_a_separator() -> None:
    assert _is_whole_markdown_table("| a | b |\n|---|---|\n| 1 | 2 |")
    assert not _is_whole_markdown_table("| a | b |\n| 1 | 2 |\n| 3 | 4 |")
    assert not _is_whole_markdown_table("Title\n|---|---|\na | b")
    assert not _is_whole_markdown_table("Title\n|---|---|\nfoo\nbar")


def test_markdown_table_needs_multiple_columns() -> None:
    # Valid separator below, but the header is a single column -> not a table.
    assert _try_detect_markdown_table(["x|", "---|---", "y|"]) is None
    assert not _is_md_separator("| --- || --- |")


def test_delimited_needs_three_rows() -> None:
    assert _try_detect_delimited(["a,b,c", "1,2,3"]) is None


def test_delimited_rejects_delimiter_only_in_header() -> None:
    # Header has commas but the data rows don't: no stable column count.
    assert _try_detect_delimited(["a,b,c", "plain", "text"]) is None


def test_delimited_rejects_inconsistent_columns() -> None:
    # Column count swings too much to be a real table.
    assert _try_detect_delimited(["a,b", "c,d", "e,f,g,h", "i,j,k,l,m"]) is None


def test_delimited_keeps_first_equal_confidence_delimiter() -> None:
    # Comma and semicolon are both consistent; the comma candidate is set first
    # and a later, no-better delimiter does not displace it.
    result = _try_detect_delimited(["a,b;c", "d,e;f", "g,h;i"])
    assert result is not None
    assert result.metadata["delimiter"] == ","


def test_looks_like_prose_distinguishes_sentences_from_rows() -> None:
    # Wordy cells (avg > 3 words/cell) read as prose even without end punctuation.
    assert _looks_like_prose(["the quick brown fox runs, over the lazy dog now"], ",")
    # Short field tuples are real CSV rows, not prose.
    assert not _looks_like_prose(["a,b,c", "1,2,3", "x,y,z"], ",")


# Parsers --------------------------------------------------------------------


def test_parse_csv_and_records() -> None:
    headers, rows = parse_csv(CSV)
    assert headers == ["name", "age", "city"]
    assert rows[0] == ["Alice", "30", "NYC"]
    records = to_records(headers, rows)
    assert records[1] == {"name": "Bob", "age": "25", "city": "LA"}


def test_parse_csv_keeps_interior_blank_rows_and_trims_the_ends() -> None:
    headers, rows = parse_csv("a,b\n1,2\n,\n3,4\n,\n5,6\n,\n")
    assert headers == ["a", "b"]
    assert rows == [["1", "2"], ["", ""], ["3", "4"], ["", ""], ["5", "6"]]
    # Empty and whitespace-only lines have no real cells and are still skipped.
    assert parse_csv("a,b\n1,2\n\n3,4\n")[1] == [["1", "2"], ["3", "4"]]
    assert parse_csv("a,b\n1,2\n  \n3,4\n")[1] == [["1", "2"], ["3", "4"]]


def test_parse_csv_normalizes_whitespace_only_interior_rows() -> None:
    headers, rows = parse_csv("a,b\n1,2\n  ,  \n3,4\n")
    assert rows == [["1", "2"], ["", ""], ["3", "4"]]


def test_parse_csv_trims_a_large_blank_prefix_in_linear_time() -> None:
    import time

    def run(n: int) -> float:
        text = ",\n" * n + "a,b\n1,2\n"
        t0 = time.perf_counter()
        headers, rows = parse_csv(text)
        elapsed = time.perf_counter() - t0
        assert headers == ["a", "b"]
        assert rows == [["1", "2"]]
        return elapsed

    small, large = run(25_000), run(200_000)
    # 8x the rows: linear stays near 8x; the old pop(0) loop was ~57x.
    assert large < max(small, 1e-3) * 25, (small, large)


def test_parse_markdown_table_drops_separator() -> None:
    headers, rows = parse_markdown_table(MARKDOWN)
    assert headers == ["name", "age"]
    assert ["Alice", "30"] in rows
    assert all("---" not in cell for row in rows for cell in row)


def test_parse_csv_keeps_empty_records() -> None:
    headers, rows = parse_csv("a,b\n1,2\n,\n3,4")
    assert headers == ["a", "b"]
    assert rows == [["1", "2"], ["", ""], ["3", "4"]]


def test_parse_csv_keeps_empty_records_tsv() -> None:
    headers, rows = parse_csv("a\tb\n1\t2\n\t\n3\t4", delimiter="\t")
    assert headers == ["a", "b"]
    assert rows == [["1", "2"], ["", ""], ["3", "4"]]


def test_parse_csv_keeps_quoted_empty_record() -> None:
    headers, rows = parse_csv('a,b\n"",""\n1,2')
    assert headers == ["a", "b"]
    assert rows[0] == ["", ""]


def test_parse_markdown_table_keeps_separator_like_body_row() -> None:
    headers, rows = parse_markdown_table("| a | b |\n|---|---|\n| 1 | 2 |\n| --- | --- |")
    assert headers == ["a", "b"]
    assert rows == [["1", "2"], ["---", "---"]]


def test_parse_markdown_table_preserves_pipes_in_inline_code_and_escapes() -> None:
    md = (
        "| Name | Type | Notes |\n"
        "| --- | --- | --- |\n"
        "| id | `string | number` | ``a | `b` | c`` |\n"
        "| mask | `a \\| b` | plain \\| pipe |\n"
        "| trail | path\\\\| exact |\n"
        "| lit | literal \\` | `string | number` |\n"
        "| stray | `unclosed | still_splits |"
    )
    headers, rows = parse_markdown_table(md)
    assert headers == ["Name", "Type", "Notes"]
    assert rows[0] == ["id", "`string | number`", "``a | `b` | c``"]
    assert rows[1] == ["mask", "`a | b`", "plain | pipe"]
    assert rows[2] == ["trail", "path\\\\", "exact"]
    assert rows[3] == ["lit", "literal \\`", "`string | number`"]
    assert rows[4] == ["stray", "`unclosed", "still_splits"]


def test_markdown_table_inline_code_pipes_keep_detection_and_rag_guard_consistent() -> None:
    # Two-cell row whose inline code contains `|` must NOT pass a 3-col check as 3 cells.
    ragged = (
        "| Name | Type | Default |\n"
        "| --- | --- | --- |\n"
        + "\n".join(f"| f_{i} | string | none |" for i in range(40))
        + "\n| x | `string | number` |"
    )
    assert detect_content_type(ragged).metadata.get("format") != "markdown"
    assert parse_tabular(ragged) is None

    # Escaped pipe in header must still reject mismatched separator column count.
    mismatched_sep = "| Region \\| Zone | Status |\n| --- | --- | --- |\n" + "\n".join(
        f"| us-east | ok_{i} |" for i in range(40)
    )
    assert detect_content_type(mismatched_sep).metadata.get("format") != "markdown"
    assert parse_tabular(mismatched_sep) is None

    # Escaped/inline-code header collapsing to <2 columns must not fall back to pipe CSV.
    escaped_single_col_header = "A \\| B\n---|---\nx|y\na|b"
    assert detect_content_type(escaped_single_col_header).content_type is not ContentType.TABULAR
    assert parse_tabular(escaped_single_col_header) is None

    # Separator row with an empty internal cell (| --- || --- |) is not a valid table.
    empty_sep_cell = "| Key \\| Alias | Status | Notes |\n| --- || --- |\n| a | ready | ok |\n| b | active | fine |"
    assert detect_content_type(empty_sep_cell).metadata.get("format") != "markdown"
    assert parse_tabular(empty_sep_cell) is None

    # Malformed markdown table with an empty separator cell and inline-code/escaped pipes
    # must reject markdown AND refuse to fall back to pipe-delimited CSV.
    malformed_empty_sep_code = (
        "Name \\| Type | Status\n--- | | ---\nid_1 | `Ready | Waiting`\nid_2 | `Ready | Waiting`"
    )
    assert detect_content_type(malformed_empty_sep_code).content_type is not ContentType.TABULAR
    assert parse_tabular(malformed_empty_sep_code) is None

    # Valid pipe-delimited CSV exports with empty fields before a dash row must still parse.
    pipe_export = "name|status\n|unknown\n---|---\nAlice|ready\nBob|pending"
    assert detect_content_type(pipe_export).metadata == {
        "format": "csv",
        "delimiter": "|",
        "columns": 2,
    }
    parsed_export = parse_tabular(pipe_export)
    assert parsed_export == (
        ["name", "status"],
        [["", "unknown"], ["---", "---"], ["Alice", "ready"], ["Bob", "pending"]],
        "csv",
    )

    pipe_export_leading_double = (
        "name|team|status\n||unknown\n---|---|---\nAlice|A|ready\nBob|B|pending"
    )
    assert detect_content_type(pipe_export_leading_double).metadata == {
        "format": "csv",
        "delimiter": "|",
        "columns": 3,
    }
    assert parse_tabular(pipe_export_leading_double) == (
        ["name", "team", "status"],
        [
            ["", "", "unknown"],
            ["---", "---", "---"],
            ["Alice", "A", "ready"],
            ["Bob", "B", "pending"],
        ],
        "csv",
    )

    pipe_export_trailing_double = (
        "name|team|status\nunknown||\n---|---|---\nAlice|A|ready\nBob|B|pending"
    )
    assert detect_content_type(pipe_export_trailing_double).metadata == {
        "format": "csv",
        "delimiter": "|",
        "columns": 3,
    }
    assert parse_tabular(pipe_export_trailing_double) == (
        ["name", "team", "status"],
        [
            ["unknown", "", ""],
            ["---", "---", "---"],
            ["Alice", "A", "ready"],
            ["Bob", "B", "pending"],
        ],
        "csv",
    )

    pipe_export_both_double = "a|b|c|d|e\n||unknown||\n---|---|---|---|---\nA|B|C|D|E\nF|G|H|I|J"
    assert detect_content_type(pipe_export_both_double).metadata == {
        "format": "csv",
        "delimiter": "|",
        "columns": 5,
    }
    assert parse_tabular(pipe_export_both_double) == (
        ["a", "b", "c", "d", "e"],
        [
            ["", "", "unknown", "", ""],
            ["---", "---", "---", "---", "---"],
            ["A", "B", "C", "D", "E"],
            ["F", "G", "H", "I", "J"],
        ],
        "csv",
    )

    # Whole one-sided markdown tables with an empty outer header cell use the parsed width.
    one_sided_trailing_2col = "Name||\n---|---\nAlice|ready\nBob|pending"
    assert detect_content_type(one_sided_trailing_2col).metadata == {
        "format": "markdown",
        "columns": 2,
    }
    assert parse_tabular(one_sided_trailing_2col) == (
        ["Name", ""],
        [["Alice", "ready"], ["Bob", "pending"]],
        "markdown",
    )

    one_sided_trailing_3col = "Dept|Name||\n---|---|---\nA|Alice|ready\nB|Bob|pending"
    assert detect_content_type(one_sided_trailing_3col).metadata == {
        "format": "markdown",
        "columns": 3,
    }
    assert parse_tabular(one_sided_trailing_3col) == (
        ["Dept", "Name", ""],
        [["A", "Alice", "ready"], ["B", "Bob", "pending"]],
        "markdown",
    )

    one_sided_leading_2col = "||Name\n|---|---\n|Alice|ready\n|Bob|pending"
    assert detect_content_type(one_sided_leading_2col).metadata == {
        "format": "markdown",
        "columns": 2,
    }
    assert parse_tabular(one_sided_leading_2col) == (
        ["", "Name"],
        [["Alice", "ready"], ["Bob", "pending"]],
        "markdown",
    )

    # Captioned framed markdown table with a blank edge header must not fall back to pipe CSV.
    captioned_framed_empty_header = (
        "Allowed states: `new|ready|blocked|done`\n\n| Job ||\n|---|---|\n| job-0 | ready |"
    )
    assert detect_content_type(captioned_framed_empty_header).content_type is not (
        ContentType.TABULAR
    )
    assert parse_tabular(captioned_framed_empty_header) is None

    # Regular unframed 4-column pipe CSV containing |Job|| and |---|---| interior rows must parse.
    interior_framed_csv = "name|team|status|other\n|Job||\n|---|---|\nBob|B|pending|y"
    assert detect_content_type(interior_framed_csv).metadata == {
        "format": "csv",
        "delimiter": "|",
        "columns": 4,
    }
    assert parse_tabular(interior_framed_csv) == (
        ["name", "team", "status", "other"],
        [
            ["", "Job", "", ""],
            ["", "---", "---", ""],
            ["Bob", "B", "pending", "y"],
        ],
        "csv",
    )

    # Same unframed 4-column pipe CSV when the row after the dash row also has empty edge fields.
    interior_framed_with_empty_body = (
        "name|team|status|other\n|Job||\n|---|---|\n|Bob|pending|\nJoe|C|ready|z"
    )
    assert detect_content_type(interior_framed_with_empty_body).metadata == {
        "format": "csv",
        "delimiter": "|",
        "columns": 4,
    }
    assert parse_tabular(interior_framed_with_empty_body) == (
        ["name", "team", "status", "other"],
        [
            ["", "Job", "", ""],
            ["", "---", "---", ""],
            ["", "Bob", "pending", ""],
            ["Joe", "C", "ready", "z"],
        ],
        "csv",
    )

    # Captioned framed markdown table whose first body row omits the closing pipe
    # and contains an escaped pipe must still refuse pipe-CSV fallback.
    captioned_missing_closing_pipe = (
        "Allowed states: `new|ready|blocked|done`\n"
        "| Job | |\n"
        "|---|---|\n"
        "| job-0 | ready \\| queued\n"
        "| job-1 | done |"
    )
    assert detect_content_type(captioned_missing_closing_pipe).content_type is not (
        ContentType.TABULAR
    )
    assert parse_tabular(captioned_missing_closing_pipe) is None

    # Valid uniform table with inline-code and escaped pipes compresses as markdown.
    valid = "| Field | Type | Notes |\n| --- | --- | --- |\n" + "\n".join(
        f"| field_{i} | `string | number` | union \\| type |" for i in range(40)
    )
    detected = detect_content_type(valid)
    assert detected.content_type is ContentType.TABULAR
    assert detected.metadata.get("format") == "markdown"
    parsed = parse_tabular(valid)
    assert parsed is not None
    assert parsed[1][0] == ["field_0", "`string | number`", "union | type"]
    compressed = TabularCompressor().compress(valid)
    assert compressed.was_modified
    assert "`string | number`" in compressed.compressed


def test_parse_tabular_rejects_ragged_fixed_width(monkeypatch) -> None:
    # Rows with differing cell counts can't be zipped under the headers
    # without misattributing columns (#1652) — must pass through.
    import headroom.transforms.tabular_ingest as ti

    monkeypatch.setattr(
        ti,
        "detect_content_type",
        lambda _c: DetectionResult(ContentType.TABULAR, 0.9, {"format": "fixed_width"}),
    )
    ragged = (
        "tool  installed  latest  status\n"
        "rtk  0.42.4  0.43.0  update available\n"
        "rtk  ✓  0.42.4  0.42.4  -  up-to-date"
    )
    assert ti.parse_tabular(ragged) is None


def test_parse_tabular_rejects_ragged_markdown(monkeypatch) -> None:
    import headroom.transforms.tabular_ingest as ti

    monkeypatch.setattr(
        ti,
        "detect_content_type",
        lambda _c: DetectionResult(ContentType.TABULAR, 0.9, {"format": "markdown"}),
    )
    ragged = "| a | b | c |\n| --- | --- | --- |\n| 1 | 2 | 3 |\n| 4 | 5 |"
    assert ti.parse_tabular(ragged) is None


def test_compress_passes_through_ragged_table(monkeypatch) -> None:
    import headroom.transforms.tabular_ingest as ti

    monkeypatch.setattr(
        ti,
        "detect_content_type",
        lambda _c: DetectionResult(ContentType.TABULAR, 0.9, {"format": "fixed_width"}),
    )
    ragged = (
        "tool  installed  latest  status\n"
        "rtk  0.42.4  0.43.0  update available\n"
        "rtk  ✓  0.42.4  0.42.4  -  up-to-date"
    )
    result = TabularCompressor().compress(ragged)
    assert not result.was_modified
    assert result.compressed == ragged


# Duplicate header names ------------------------------------------------------


def _duplicate_header_csv() -> str:
    # A SQL join result: the same column name appears twice (#4277).
    return "id,name,id,name\n" + "".join(f"{i},user_{i},{100 + i},org_{i % 3}\n" for i in range(40))


def test_parse_tabular_rejects_duplicate_headers() -> None:
    # Two columns with the same name cannot be zipped into records without one
    # overwriting the other, so the earlier column's values would be lost.
    assert parse_tabular(_duplicate_header_csv()) is None


def test_parse_tabular_rejects_duplicate_blank_markdown_headers(monkeypatch) -> None:
    import headroom.transforms.tabular_ingest as ti

    monkeypatch.setattr(
        ti,
        "detect_content_type",
        lambda _c: DetectionResult(ContentType.TABULAR, 0.9, {"format": "markdown"}),
    )
    # Two blank header cells collapse to the same "" key.
    blank = "|  |  |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |"
    assert ti.parse_tabular(blank) is None


def test_compress_passes_through_a_table_with_duplicate_headers() -> None:
    content = _duplicate_header_csv()

    result = TabularCompressor().compress(content)

    assert not result.was_modified
    assert result.compressed == content


_JOIN_CSV = "id,name,id,name\n1,alice,10,acme\n2,bob,20,globex\n3,carol,30,initech\n"
_BLANK_HEADER_MARKDOWN = (
    "| id | | |\n| --- | --- | --- |\n| 1 | alice | x |\n| 2 | bob | y |\n| 3 | carol | z |"
)


@pytest.mark.parametrize("content", [_JOIN_CSV, _BLANK_HEADER_MARKDOWN])
def test_parse_tabular_rejects_duplicate_headers_upstream(content: str) -> None:
    # Records are keyed by header, so a repeated name keeps only its last
    # column: `alice` and `bob` would vanish from the compressed table.
    assert parse_tabular(content) is None


def test_compress_passes_through_duplicate_headers_upstream() -> None:
    # Large enough that SmartCrusher would otherwise save bytes on it.
    content = "id,name,id,name\n" + "".join(
        f"{i},user_{i},{100 + i},org_{i % 3}\n" for i in range(40)
    )
    result = TabularCompressor().compress(content)
    assert not result.was_modified
    assert result.compressed == content


def test_router_keeps_every_column_of_a_table_with_duplicate_headers() -> None:
    content = _duplicate_header_csv()

    result = ContentRouter().compress(content)

    # No column may be dropped, and the remaining values must not be
    # relabelled as if they came from the dropped columns.
    for value in ("user_7", "org_1", "100", "107"):
        assert value in result.compressed


def _csv_with_an_oversized_cell() -> str:
    # csv.field_size_limit is 128 KB per cell; one pasted document, log excerpt
    # or base64 blob in a column goes past it.
    return "id,title,body\nl,short,ok\n2,long,{}\n".format("x" * 200_000)


def test_parse_csv_gives_up_on_a_cell_past_the_field_size_limit() -> None:
    headers, rows = parse_csv(_csv_with_an_oversized_cell())

    # csv.Error: field larger than field limit (131072) before this.
    assert (headers, rows) == ([], [])


def test_compress_passes_through_a_table_with_an_oversized_cell() -> None:
    content = _csv_with_an_oversized_cell()

    result = TabularCompressor().compress(content)

    assert not result.was_modified
    assert result.compressed == content


def test_parse_tabular_returns_none_for_non_tabular() -> None:
    assert parse_tabular("just a normal paragraph here") is None


def test_parse_fixed_width() -> None:
    headers, rows = parse_fixed_width("name    age   city\nAlice   30    NYC\nBob     25    LA")
    assert headers == ["name", "age", "city"]
    assert rows[0] == ["Alice", "30", "NYC"]


def test_parse_fixed_width_never_splits_on_double_spaces_inside_a_cell() -> None:
    # One-space gutter between USER and COMMAND on the 4444 row, and a double
    # space inside that row's COMMAND cell. A 2+ space split returned
    # ['4444', 'sysadmin1 sleep', '60'] (COMMAND=60), still three cells. A
    # one-space gap cannot be told apart from a space inside a cell, so the
    # table is not parsed and passes through verbatim.
    table = (
        "PID   USER      COMMAND\n"
        "1     root      /sbin/init\n"
        "22    www-data  nginx\n"
        "4444  sysadmin1 sleep  60\n"
        "5     root      cron"
    )
    assert parse_fixed_width(table) == ([], [])


def test_parse_fixed_width_keeps_an_empty_cell_empty() -> None:
    # An empty STATUS next to a NOTE with a double space used to read as
    # STATUS='two', NOTE='words'. Here the other NOTE cells are longer, so the
    # grid is unambiguous and the empty cell stays empty.
    table = (
        "NAME   STATUS  NOTE\n"
        "alpha  ok      fine-and-dandy-things\n"
        "beta           two  words\n"
        "gamma  ok      fine-and-dandy-things"
    )
    headers, rows = parse_fixed_width(table)
    assert headers == ["NAME", "STATUS", "NOTE"]
    assert rows[1] == ["beta", "", "two  words"]


def test_parse_fixed_width_never_shifts_a_value_when_the_grid_is_ambiguous() -> None:
    # 'fine' covers one of the two spaces inside 'two  words', so no 2-wide
    # gutter opens there and NOTE keeps the whole value. The one wrong answer
    # is putting 'two' under STATUS.
    table = (
        "NAME   STATUS  NOTE\nalpha  ok      fine\nbeta           two  words\ngamma  ok      fine"
    )
    headers, rows = parse_fixed_width(table)
    assert headers == ["NAME", "STATUS", "NOTE"]
    assert rows[1] == ["beta", "", "two  words"]


def test_parse_fixed_width_refuses_a_row_that_crosses_a_column_boundary() -> None:
    table = "NAME  STATUS\nalphabetical  ok\nbeta  ok"
    assert parse_fixed_width(table) == ([], [])


def test_parse_tabular_fixed_width_control_matches_kubectl_columns(monkeypatch) -> None:
    import headroom.transforms.tabular_ingest as ti

    monkeypatch.setattr(
        ti,
        "detect_content_type",
        lambda _c: DetectionResult(ContentType.TABULAR, 0.9, {"format": "fixed_width"}),
    )
    parsed = ti.parse_tabular(KUBECTL)
    assert parsed is not None
    headers, rows, _fmt = parsed
    assert headers == ["NAME", "READY", "STATUS", "RESTARTS", "AGE"]
    assert rows[2] == ["worker-5c8d7f9b8-lq2vx", "1/1", "Running", "2", "5h"]


def test_to_records_empty_headers_returns_empty() -> None:
    assert to_records([], [["a", "b"]]) == []


def test_parse_csv_blank_returns_empty() -> None:
    assert parse_csv("   \n  \n") == ([], [])


def test_parse_markdown_table_too_short_returns_empty() -> None:
    assert parse_markdown_table("| only one row |") == ([], [])


def test_parse_fixed_width_too_short_returns_empty() -> None:
    assert parse_fixed_width("a single line") == ([], [])


def test_parse_tabular_dispatches_fixed_width(monkeypatch) -> None:
    # Drive the fixed_width dispatch branch directly with a stubbed detection
    # result, independent of the detector's thresholds.
    import headroom.transforms.tabular_ingest as ti

    monkeypatch.setattr(
        ti,
        "detect_content_type",
        lambda _c: DetectionResult(ContentType.TABULAR, 0.9, {"format": "fixed_width"}),
    )
    headers, rows, fmt = ti.parse_tabular("name    age\nAlice   30\nBob     25")
    assert fmt == "fixed_width"
    assert headers == ["name", "age"]
    assert rows[0] == ["Alice", "30"]


def test_parse_tabular_rejects_single_column_fixed_width(monkeypatch) -> None:
    import headroom.transforms.tabular_ingest as ti

    monkeypatch.setattr(
        ti,
        "detect_content_type",
        lambda _c: DetectionResult(ContentType.TABULAR, 0.9, {"format": "fixed_width"}),
    )
    # Single-space rows split into one cell each; that is not a table.
    assert (
        ti.parse_tabular("-rw-r--r-- 1 a b 1 f\n-rw-r--r-- 1 a b 2 g\n-rw-r--r-- 1 a b 3 h") is None
    )


def test_parse_tabular_none_when_no_data_rows_survive() -> None:
    # Detected as a markdown table, but it is header + separator rows only:
    # nothing survives as a data row, so parse_tabular bails to None.
    assert parse_tabular("| a | b |\n| --- | --- |") is None


def test_compression_ratio_zero_for_empty_original() -> None:
    result = TabularCompressionResult(
        compressed="", original="", was_modified=False, fmt="csv", rows=0, columns=0
    )
    assert result.compression_ratio == 0.0


# Bridge compressor ----------------------------------------------------------


def test_verbose_markdown_compresses() -> None:
    result = TabularCompressor().compress(_verbose_markdown())
    assert result.was_modified
    assert len(result.compressed) < len(result.original)
    assert result.compression_ratio < 1.0
    assert result.fmt == "markdown"


def test_compact_unique_csv_passes_through() -> None:
    # All-unique compact rows have nothing losslessly removable.
    result = TabularCompressor().compress(CSV)
    assert not result.was_modified
    assert result.compressed == CSV


def test_compress_keeps_a_document_with_a_table_whole() -> None:
    # Only the table's rows used to come back, as JSON, with the prose and the
    # other command's output silently gone.
    result = TabularCompressor().compress(_DOC_WITH_TABLE)
    assert not result.was_modified
    assert result.compressed == _DOC_WITH_TABLE


def test_non_tabular_passes_through_unmodified() -> None:
    # Unparseable prose returns the original content untouched.
    text = "just a normal paragraph here"
    result = TabularCompressor().compress(text)
    assert not result.was_modified
    assert result.compressed == text


# Router wiring --------------------------------------------------------------


def test_router_routes_tabular() -> None:
    result = ContentRouter().compress(_verbose_markdown())
    assert result.strategy_used is CompressionStrategy.TABULAR
    assert result.total_compressed_tokens <= result.total_original_tokens


def test_router_caches_tabular_compressor() -> None:
    router = ContentRouter()
    first = router._get_tabular_compressor()
    assert first is router._get_tabular_compressor()  # second call returns the cached instance


def test_router_tabular_passthrough_when_compressor_unavailable(monkeypatch) -> None:
    # Defensive guard: if the tabular compressor can't be constructed, routing to
    # TABULAR leaves content untouched instead of crashing.
    md = _verbose_markdown()
    router = ContentRouter()
    monkeypatch.setattr(router, "_get_tabular_compressor", lambda: None)
    result = router.compress(md)
    assert result.compressed == md
    assert result.tokens_saved == 0


def test_router_respects_disable_flag() -> None:
    # Disabling skips the tabular compressor: content passes through unchanged
    # (the selected strategy label may still read TABULAR, like other disabled
    # compressors).
    md = _verbose_markdown()
    cfg = ContentRouterConfig(enable_tabular_compressor=False)
    result = ContentRouter(cfg).compress(md)
    assert result.compressed == md
    assert result.tokens_saved == 0


# Router: tables never fall back to Kompress (#3652) -------------------------


def _record_kompress_calls(monkeypatch) -> list[str]:
    calls: list[str] = []

    def fake(self, content, context, question=None, target_ratio=None):
        calls.append(content)
        return "x", 1  # would "win" on savings if the router ever called it

    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    monkeypatch.setattr(ContentRouter, "_try_ml_compressor", fake)
    return calls


def test_router_keeps_every_value_of_ls_output(monkeypatch) -> None:
    calls = _record_kompress_calls(monkeypatch)
    payload = _ls_issue_payload()
    result = ContentRouter(ContentRouterConfig()).compress(payload)
    # Only the padding between columns goes (command_layout.py).
    assert [line.split() for line in result.compressed.splitlines()] == [
        line.split() for line in payload.splitlines()
    ]
    assert calls == []
    assert result.strategy_used is CompressionStrategy.LOSSLESS


def test_router_does_not_route_a_document_with_a_table_to_tabular(monkeypatch) -> None:
    _record_kompress_calls(monkeypatch)
    result = ContentRouter(ContentRouterConfig()).compress(_DOC_WITH_TABLE)
    assert result.strategy_used is not CompressionStrategy.TABULAR


def test_router_does_not_kompress_a_ragged_csv(monkeypatch) -> None:
    calls = _record_kompress_calls(monkeypatch)
    csv = "id,name,city\n" + "\n".join(f"{i},user_{i},city_{i % 5}" for i in range(30))
    csv += "\n99,extra,field,here"
    assert detect_content_type(csv).content_type is ContentType.TABULAR
    result = ContentRouter(ContentRouterConfig()).compress(csv)
    assert result.compressed == csv
    assert calls == []


def test_fixed_width_read_stays_protected(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    assert _read_output_should_be_protected(_ls_issue_payload()) is True
    csv = "id,name,city\n" + "\n".join(f"{i},user_{i},city_{i % 5}" for i in range(30))
    assert _read_output_should_be_protected(csv) is False


# Binary spreadsheet ingestion -----------------------------------------------


def test_rows_to_csv_drops_trailing_empty_rows_and_has_no_dangling_cr() -> None:
    """Trailing all-empty rows are dropped and the output has no stray ``\\r``.

    openpyxl's used-range routinely extends past the last data row, so a sheet
    commonly ends in ``(None, None, ...)`` tuples. Those were emitted as blank
    ``,`` rows, and ``csv.writer``'s default ``\\r\\n`` terminator combined with
    ``.strip("\\n")`` left a dangling ``\\r`` — noise fed straight to the LLM.
    """
    from headroom.transforms.spreadsheet_ingest import _rows_to_csv

    rendered = _rows_to_csv(
        [["Name", "Age"], ["Alice", "30"], [None, None], ["", "  "], [None, None]]
    )
    assert rendered == "Name,Age\nAlice,30"
    assert "\r" not in rendered

    # Interior empty rows are preserved (only the trailing run is dropped).
    assert _rows_to_csv([["a", "b"], [None, None], ["c", "d"], [None, None]]) == "a,b\n,\nc,d"

    # A fully empty sheet renders to the empty string.
    assert _rows_to_csv([[None, None], ["", ""]]) == ""


@pytest.mark.skipif(not _HAS_OPENPYXL, reason="openpyxl not installed")
def test_load_and_compress_xlsx(tmp_path) -> None:
    import openpyxl

    from headroom import compress_spreadsheet
    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    ws.append(["id", "name", "dept", "status"])
    for i in range(40):
        ws.append([i, f"user_{i}", ["eng", "sales", "ops"][i % 3], "active"])
    wb.create_sheet("Empty")  # should be skipped
    path = tmp_path / "sample.xlsx"
    wb.save(path)

    sheets = load_spreadsheet(path)
    assert list(sheets) == ["Data"]
    assert sheets["Data"].splitlines()[0] == "id,name,dept,status"

    result = compress_spreadsheet(str(path))
    assert result.tokens_after <= result.tokens_before


@pytest.mark.skipif(not _HAS_OPENPYXL, reason="openpyxl not installed")
def test_compress_spreadsheet_empty_workbook_returns_empty(tmp_path) -> None:
    import openpyxl

    from headroom import compress_spreadsheet

    wb = openpyxl.Workbook()  # one empty sheet, no rows
    path = tmp_path / "empty.xlsx"
    wb.save(path)

    result = compress_spreadsheet(str(path))
    assert result.messages == []
    assert result.tokens_saved == 0


def test_load_xls_renders_cells_like_the_xlsx_loader(tmp_path) -> None:
    """xlrd hands back the raw storage, not the value.

    A date is the serial number Excel keeps it as, a boolean is 1 or 0, and
    every number is a double, so a whole number arrives as ``12.0``. The two
    loaders then disagree about the same workbook, and the date is no longer
    recoverable from the text.
    """
    xlwt = pytest.importorskip("xlwt")
    pytest.importorskip("xlrd")

    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    date_style = xlwt.XFStyle()
    date_style.num_format_str = "YYYY-MM-DD"

    book = xlwt.Workbook()
    sheet = book.add_sheet("Data")
    for column, heading in enumerate(["When", "Active", "Units", "Rate", "Text"]):
        sheet.write(0, column, heading)
    sheet.write(1, 0, datetime.date(2024, 1, 1), date_style)
    sheet.write(1, 1, True)
    sheet.write(1, 2, 12)
    sheet.write(1, 3, 1.5)
    sheet.write(1, 4, "ok")
    path = tmp_path / "legacy.xls"
    book.save(path)

    rows = load_spreadsheet(path)["Data"].splitlines()

    assert rows[0] == "When,Active,Units,Rate,Text"
    # 45292.0,1,12.0,1.5,ok before this.
    assert rows[1] == "2024-01-01 00:00:00,True,12,1.5,ok"


def test_load_xls_renders_a_time_only_cell_as_a_time(tmp_path) -> None:
    """A time carries no date, so xlrd reports year, month and day as zero."""
    xlwt = pytest.importorskip("xlwt")
    pytest.importorskip("xlrd")
    openpyxl = pytest.importorskip("openpyxl")

    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    time_style = xlwt.XFStyle()
    time_style.num_format_str = "HH:MM:SS"

    book = xlwt.Workbook()
    sheet = book.add_sheet("Data")
    sheet.write(0, 0, "Starts")
    sheet.write(1, 0, datetime.time(12, 0, 0), time_style)
    xls_path = tmp_path / "legacy.xls"
    book.save(xls_path)

    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = "Data"
    worksheet.append(["Starts"])
    worksheet.append([datetime.time(12, 0, 0)])
    xlsx_path = tmp_path / "modern.xlsx"
    workbook.save(xlsx_path)

    # ValueError: year 0 is out of range before this.
    assert load_spreadsheet(xls_path)["Data"] == load_spreadsheet(xlsx_path)["Data"]
    assert load_spreadsheet(xls_path)["Data"].splitlines()[1] == "12:00:00"


def test_load_xls_and_xlsx_agree_above_the_exact_integer_range(tmp_path) -> None:
    """A double cannot hold consecutive integers past 2**53.

    ``_xls_cell`` converted any integral double with ``int()``, so a sheet
    holding 123456789012345678 rendered the double's exact value, 123456789012345680
    -- two fabricated digits presented to an agent as a precise identifier. The
    .xlsx loader has always rendered the float, which at least says
    "approximate", so bounding the conversion to the exactly-representable range
    keeps the ``12.0 -> 12`` fix from #3616 and restores agreement (#3695).
    """
    xlwt = pytest.importorskip("xlwt")
    pytest.importorskip("xlrd")
    openpyxl = pytest.importorskip("openpyxl")

    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    small, big = 12, 1.2345678901234568e17

    xls_book = xlwt.Workbook()
    xls_sheet = xls_book.add_sheet("Data")
    xls_sheet.write(0, 0, "Small")
    xls_sheet.write(0, 1, "Big")
    xls_sheet.write(1, 0, small)
    xls_sheet.write(1, 1, big)
    xls_path = tmp_path / "legacy.xls"
    xls_book.save(xls_path)

    # openpyxl is the reference the .xls path is written against, so the expected
    # rendering is the float repr it yields for the same value.
    openpyxl_wb = openpyxl.Workbook()
    openpyxl_sheet = openpyxl_wb.active
    openpyxl_sheet.title = "Data"
    openpyxl_sheet.append(["Small", "Big"])
    openpyxl_sheet.append([small, big])
    openpyxl_wb.save(tmp_path / "modern.xlsx")

    xls_row = load_spreadsheet(xls_path)["Data"].splitlines()[1]
    xlsx_row = load_spreadsheet(tmp_path / "modern.xlsx")["Data"].splitlines()[1]
    small_field, big_field = xls_row.split(",")

    # The #3616 win has to survive the bound: a small whole number is still an int.
    assert small_field == "12"
    # And the fabricated integer must be gone: the cell is rendered as the double
    # it is, which reads as an approximation instead of an exact identifier.
    assert big_field == repr(big)
    assert big_field != str(int(big))
    # Parity, asserted against the other loader rather than against my own
    # expectation. Small values agree verbatim; above the range openpyxl writes a
    # double with only 15 significant digits, so that side loses a digit on its
    # own and the rows cannot be string-equal. The promise this fix makes is
    # about magnitude: the two loaders agree to well within one unit in the last
    # place of the stored value (16 here), and neither hands the agent the
    # exact-looking decimal of the typed number.
    xlsx_small, xlsx_big = xlsx_row.split(",")
    assert small_field == xlsx_small == "12"
    assert abs(float(big_field) - float(xlsx_big)) <= 16


def test_load_xls_and_xlsx_agree_at_the_exact_integer_boundary(tmp_path) -> None:
    """2**53 and -2**53 are exactly representable and openpyxl loads them as
    integers, so the .xls path must convert them too - the bound is inclusive.
    One step outside, the double cannot hold the value; what matters is that no
    digits are invented, and the two loaders then differ only in the trailing
    ``.0`` that marks a value as approximate.
    """
    xlwt = pytest.importorskip("xlwt")
    pytest.importorskip("xlrd")
    openpyxl = pytest.importorskip("openpyxl")

    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    boundary = 2**53
    values = [boundary, -boundary, boundary - 2, boundary + 2]

    xls_book = xlwt.Workbook()
    xls_sheet = xls_book.add_sheet("Data")
    xls_sheet.write(0, 0, "Value")
    for row, value in enumerate(values, start=1):
        xls_sheet.write(row, 0, float(value))
    xls_path = tmp_path / "boundary.xls"
    xls_book.save(xls_path)

    xlsx_wb = openpyxl.Workbook()
    xlsx_sheet = xlsx_wb.active
    xlsx_sheet.title = "Data"
    xlsx_sheet.append(["Value"])
    for value in values:
        xlsx_sheet.append([int(value)])
    xlsx_path = tmp_path / "boundary.xlsx"
    xlsx_wb.save(xlsx_path)

    xls = [line.split(",")[0] for line in load_spreadsheet(xls_path)["Data"].splitlines()[1:]]
    xlsx = [line.split(",")[0] for line in load_spreadsheet(xlsx_path)["Data"].splitlines()[1:]]

    # Inside the range (and exactly on it) the two loaders agree verbatim.
    assert xls[0] == xlsx[0] == "9007199254740992"
    assert xls[1] == xlsx[1] == "-9007199254740992"
    assert xls[2] == xlsx[2] == "9007199254740990"
    # Above it the .xls side keeps the float marker, and the digits are the same.
    assert xls[3].removesuffix(".0") == xlsx[3] == "9007199254740994"
    assert all(not field.endswith(".0") or float(field) == int(float(field)) for field in xls)


def test_load_xls_and_xlsx_agree_on_the_same_values(tmp_path) -> None:
    """The reference: openpyxl is what the .xls path is matching."""
    xlwt = pytest.importorskip("xlwt")
    pytest.importorskip("xlrd")
    openpyxl = pytest.importorskip("openpyxl")

    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    date_style = xlwt.XFStyle()
    date_style.num_format_str = "YYYY-MM-DD"
    book = xlwt.Workbook()
    sheet = book.add_sheet("Data")
    sheet.write(0, 0, "When")
    sheet.write(0, 1, "Active")
    sheet.write(0, 2, "Units")
    sheet.write(1, 0, datetime.date(2024, 1, 1), date_style)
    sheet.write(1, 1, True)
    sheet.write(1, 2, 12)
    xls_path = tmp_path / "legacy.xls"
    book.save(xls_path)

    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    worksheet.title = "Data"
    worksheet.append(["When", "Active", "Units"])
    worksheet.append([datetime.date(2024, 1, 1), True, 12])
    xlsx_path = tmp_path / "modern.xlsx"
    workbook.save(xlsx_path)

    assert load_spreadsheet(xls_path) == load_spreadsheet(xlsx_path)


class _StubXlsCell:
    """The whole surface ``_xls_cell`` reads: xlrd's ``ctype`` and ``value``."""

    def __init__(self, ctype: int, value: object) -> None:
        self.ctype = ctype
        self.value = value


@pytest.mark.parametrize("value", [12.0, 1e15, float(2**53 - 1), float(2**53), float(-(2**53))])
def test_xls_cell_converts_exact_whole_numbers_to_int(value: float) -> None:
    """At or below 2**53 every integer is representable, so ``int()`` loses nothing.

    The bound is inclusive at both ends: +/-2**53 is exactly representable, and
    openpyxl reads the same value from an .xlsx as an ``int``, so excluding it
    would make the two loaders disagree at exactly the boundary.
    """
    xlrd = pytest.importorskip("xlrd")

    from headroom.transforms.spreadsheet_ingest import _xls_cell

    rendered = _xls_cell(_StubXlsCell(xlrd.XL_CELL_NUMBER, value), 0)

    assert isinstance(rendered, int)
    assert rendered == int(value)


@pytest.mark.parametrize(
    "value",
    [float(2**53 + 2), float(-(2**53) - 2), 1e16, 1e20, 123456789012345678.0],
)
def test_xls_cell_keeps_numbers_past_2_53_as_floats(value: float) -> None:
    """Past 2**53 ``int()`` would fabricate digits the workbook never held.

    ``2**53 + 2`` is the first whole number above the boundary (``2**53 + 1``
    is not representable at all), and ``-(2**53) - 2`` its negative mirror.

    xlrd hands back a double, and above 2**53 consecutive integers are no longer
    representable, so ``int()`` renders the double's exact value rather than the
    number that was typed: a cell holding 123456789012345678 prints as
    123456789012345680 -- an identifier that reads as exact and is wrong in its
    last two digits. The float repr says "approximate" out loud, and is also what
    the .xlsx loader shows for the same workbook.
    """
    xlrd = pytest.importorskip("xlrd")

    from headroom.transforms.spreadsheet_ingest import _xls_cell

    rendered = _xls_cell(_StubXlsCell(xlrd.XL_CELL_NUMBER, value), 0)

    assert isinstance(rendered, float)
    assert rendered == value


def test_load_spreadsheet_rejects_unknown_extension(tmp_path) -> None:
    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    bad = tmp_path / "data.txt"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Unsupported"):
        load_spreadsheet(bad)


def test_load_spreadsheet_missing_file(tmp_path) -> None:
    from headroom.transforms.spreadsheet_ingest import load_spreadsheet

    with pytest.raises(FileNotFoundError):
        load_spreadsheet(tmp_path / "nope.xlsx")


def test_parse_fixed_width_keeps_multiword_headers_and_values_whole():
    text = (
        "First Name      AGE  CITY\n"
        "Alice Brown     30   LA\n"
        "Carol Green     25   SF\n"
        "David White     40   NY\n"
        "Frank Young     32   TX"
    )
    headers, rows = parse_fixed_width(text)
    assert headers == ["First Name", "AGE", "CITY"]
    assert rows[0] == ["Alice Brown", "30", "LA"]


def test_parse_fixed_width_cost_follows_input_length():
    # Many short rows plus one very long cell: checking every row at every
    # position of the longest row was ~20M checks for 33 KB of input.
    import time

    text = "KEY  FLAG  VALUE\n" + "a    b     c\n" * 1000 + "a    b     " + "z" * 20000
    t0 = time.perf_counter()
    headers, rows = parse_fixed_width(text)
    elapsed = time.perf_counter() - t0
    assert headers == ["KEY", "FLAG", "VALUE"]
    assert rows[-1][2] == "z" * 20000
    assert elapsed < 0.05, f"parse took {elapsed:.3f}s for {len(text)} chars"


def test_psql_pipe_table_with_footer_and_constant_columns():
    psql = "\n".join(
        [
            " id | username | email | role | status ",
            "----+----------+-------+------+--------",
            *[
                f" {i}  | user_{i:02d}  | user_{i:02d}@acme.io | member | active"
                for i in range(1, 21)
            ],
            "(20 rows)",
        ]
    )
    res = TabularCompressor().compress(psql)
    assert res.was_modified
    assert res.rows == 20
    assert res.strategy == "tabular_const_hoist"
    assert '"role":"member"' in res.compressed
    assert '"status":"active"' in res.compressed
    assert len(res.compressed) < len(psql) * 0.7


def test_hoist_constant_columns_round_trips_delimiters_newlines_and_order():
    from headroom.transforms.tabular_ingest import _decode_hoisted_table, _hoist_constant_columns

    headers = ["plan", "id", "region", "note"]
    rows = [["team, region=us", str(i), "eu", "line1\nline2"] for i in range(1, 6)]
    encoded = _hoist_constant_columns(headers, rows)
    assert encoded is not None
    assert _decode_hoisted_table(encoded) == (headers, rows)


def test_ordinary_pipe_csv_preserves_quoted_newlines_and_edge_spaces():
    csv_text = (
        "id|label|notes\n"
        '1|"  long repeated label  "|"before\n(2 rows)\n----+----\nafter"\n'
        '2|"  long repeated label  "|"row 2"\n'
        '3|"  long repeated label  "|"row 3"\n'
        '4|"  long repeated label  "|"row 4"\n'
    )
    headers, rows = parse_csv(csv_text, delimiter="|")
    assert headers == ["id", "label", "notes"]
    assert rows[0][1] == "  long repeated label  "
    assert "(2 rows)" in rows[0][2]
    assert "----+----" in rows[0][2]


def test_hoist_with_embedded_cr_does_not_abort_compression():
    csv_text = (
        "notes,kind\n"
        '"foo\rbar",analytics\n'
        '"second row",analytics\n'
        '"third row",analytics\n'
        '"fourth row",analytics\n'
    )
    res = TabularCompressor().compress(csv_text)
    assert isinstance(res.compressed, str)


def _psql_continuation_table(role: str, footer: str | None) -> str:
    # psql marks a value that continues on the next line with ``+`` in the
    # column-separator slot; the next line carries the rest with empty key cells.
    lines = [
        " id | name   |  role  ",
        "----+--------+--------",
        f"  1 | first +| {role}",
        "    | second | ",
        *[f"{i:3} | sample | {role}" for i in range(2, 21)],
    ]
    if footer is not None:
        lines.append(footer)
    return "\n".join(lines)


@pytest.mark.parametrize(
    ("role", "footer"),
    [("member", "(20 rows)"), ("", None), ("member", None)],
    ids=["with-footer", "empty-role-no-footer", "no-footer"],
)
def test_psql_continuation_lines_pass_through(role, footer):
    text = _psql_continuation_table(role, footer)
    assert parse_tabular(text) is None
    res = TabularCompressor().compress(text)
    assert not res.was_modified
    assert res.compressed == text


def test_psql_footer_count_mismatch_passes_through():
    text = "\n".join(
        [
            " id | name   |  role  ",
            "----+--------+--------",
            *[f"{i:3} | sample | member" for i in range(1, 21)],
            "(19 rows)",
        ]
    )
    assert parse_tabular(text) is None
    res = TabularCompressor().compress(text)
    assert not res.was_modified
    assert res.compressed == text


def test_psql_footer_count_match_still_parses():
    text = "\n".join(
        [
            " id | name   |  role  ",
            "----+--------+--------",
            *[f"{i:3} | sample | member" for i in range(1, 21)],
            "(20 rows)",
        ]
    )
    parsed = parse_tabular(text)
    assert parsed is not None
    assert len(parsed[1]) == 20
    assert parsed[1][0] == ["1", "sample", "member"]


def test_separator_inside_quoted_pipe_csv_header_is_not_psql():
    text = "\n".join(
        [
            'id|role|"notes',
            "----+----+----",
            '1|long_repeated_group|extra"',
            *[f'{i}|long_repeated_group|"  note {i}  "' for i in range(2, 22)],
        ]
    )
    parsed = parse_tabular(text)
    assert parsed is not None
    assert parsed[:2] == parse_csv(text, "|")
    assert len(parsed[1]) == 20
    assert parsed[1][0][0] == "2"
    assert parsed[1][0][2] == "  note 2  "


def test_psql_literal_trailing_plus_with_matching_footer_parses():
    text = "\n".join(
        [
            " id | language ",
            "----+----------",
            *[f"{i:3} | C++" for i in range(1, 41)],
            "(40 rows)",
        ]
    )
    parsed = parse_tabular(text)
    assert parsed is not None
    assert len(parsed[1]) == 40
    assert parsed[1][0] == ["1", "C++"]


def test_psql_last_column_keeps_trailing_spaces():
    text = "\n".join(
        [
            " id | language ",
            "----+----------",
            *[f"{i:3} | {'C++ ' if i % 2 else 'C++'}" for i in range(1, 41)],
            "(40 rows)",
        ]
    )
    parsed = parse_tabular(text)
    assert parsed is not None
    assert [row[1] for row in parsed[1][:2]] == ["C++ ", "C++"]
    res = TabularCompressor().compress(text)
    assert '"language":"C++"' not in res.compressed


def test_psql_crlf_line_endings_do_not_leak_into_values():
    text = "\r\n".join(
        [
            " id | language ",
            "----+----------",
            *[f"{i:3} | {'C++ ' if i % 2 else 'member'}" for i in range(1, 41)],
            "(40 rows)",
        ]
    )
    parsed = parse_tabular(text)
    assert parsed is not None
    assert [row[1] for row in parsed[1][:2]] == ["C++ ", "member"]
    assert not any("\r" in cell for row in parsed[1] for cell in row)


def _psql_language_table(values: list[str]) -> str:
    return "\n".join(
        [
            " id |  role  | language",
            "----+--------+----------",
            *[f"{i:3} | member | {value}" for i, value in enumerate(values, start=1)],
            f"({len(values)} rows)",
        ]
    )


def test_psql_text_column_keeps_leading_spaces_after_the_pad():
    # psql left-aligns text after exactly one pad space, so a value that
    # starts with a space keeps it; a right-aligned numeric column loses its
    # alignment padding.
    values = [" C++" if i % 2 else "C++" for i in range(1, 41)]
    headers, rows, _ = parse_tabular(_psql_language_table(values))
    assert headers == ["id", "role", "language"]
    assert [row[-1] for row in rows[:2]] == [" C++", "C++"]
    assert [row[0] for row in rows[:2]] == ["1", "2"]
    res = TabularCompressor().compress(_psql_language_table(values))
    assert '"language":"C++"' not in res.compressed


def test_psql_hoist_keeps_trailing_space_in_the_final_varying_cell():
    values = ["C++" if i % 2 else "C++ " for i in range(1, 41)]
    res = TabularCompressor().compress(_psql_language_table(values))
    assert res.strategy == "tabular_const_hoist"
    assert '"role":"member"' in res.compressed
    assert res.compressed.endswith("C++ ")


def test_psql_right_aligned_money_drops_alignment_padding():
    # psql right-aligns money; ` $1.00` under `$10.00` is alignment, not data.
    text = "\n".join(
        [
            " id | amount ",
            "----+--------",
            *[f"{i:3} | {'$10.00' if i % 2 else ' $1.00'}" for i in range(1, 41)],
            "(40 rows)",
        ]
    )
    parsed = parse_tabular(text)
    assert parsed is not None
    assert [row[1] for row in parsed[1][:2]] == ["$10.00", "$1.00"]


def test_psql_leading_space_in_a_column_wider_than_its_values_is_data():
    # Right alignment fills the display width (``----`` minus the two pad
    # spaces); values narrower than it are left-aligned, so a leading space
    # is data in an interior column and in the final one.
    money = ["$10.00" if i % 2 else " $1.00" for i in range(1, 41)]
    final = "\n".join(
        [
            " id |  role  | category_label",
            "----+--------+----------------",
            *[f"{i:3} | member | {value}" for i, value in enumerate(money, start=1)],
            "(40 rows)",
        ]
    )
    interior = "\n".join(
        [
            " id | category_label | role",
            "----+----------------+--------",
            *[f"{i:3} | {value:14} | member" for i, value in enumerate(money, start=1)],
            "(40 rows)",
        ]
    )
    for text, col in [(final, -1), (interior, 1)]:
        headers, rows, _ = parse_tabular(text)
        assert [row[col] for row in rows[:2]] == ["$10.00", " $1.00"]
        assert [row[0] for row in rows[:2]] == ["1", "2"]
        res = TabularCompressor().compress(text)
        assert res.compressed == text or " $1.00" in res.compressed


def test_psql_padding_removal_keeps_nonbreaking_spaces():
    # psql pads with ASCII spaces only; a trailing U+00A0 is data.
    labels = [" paid" if i % 2 else " paid\u00a0" for i in range(1, 41)]
    text = "\n".join(
        [
            " id | category_label | role",
            "----+----------------+--------",
            *[f"{i:3} | {label:14} | member" for i, label in enumerate(labels, start=1)],
            "(40 rows)",
        ]
    )
    headers, rows, _ = parse_tabular(text)
    assert [row[1] for row in rows[:2]] == [" paid", " paid\u00a0"]
    res = TabularCompressor().compress(text)
    assert '"category_label":" paid"' not in res.compressed


def test_psql_right_aligned_column_of_unknown_format_passes_through():
    # Equal-width cells with leading spaces could be alignment or data; psql's
    # display cannot tell, so the table is left as is.
    text = "\n".join(
        [
            " id | code ",
            "----+------",
            *[f"{i:3} | {'ab-1' if i % 2 else '  x1'}" for i in range(1, 41)],
            "(40 rows)",
        ]
    )
    res = TabularCompressor().compress(text)
    assert res.compressed == text


def test_psql_wrapped_last_column_without_footer_passes_through():
    # Wrapped mode starts a continuation with ``.`` in place of the pad space
    # after ``|``; with no footer there is no row count to catch the extra line.
    rows = []
    for i in range(1, 21):
        rows.append(f"{i:3} | member | the first part.")
        rows.append("    |        |. continued")
    text = "\n".join([" id |  role  | note", "----+--------+------", *rows])
    assert TabularCompressor().compress(text).compressed == text
