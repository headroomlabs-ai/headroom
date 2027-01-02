"""Timestamped log lines must never be folded as grep ``path:line:content`` rows.

``2026-09-02 14:30:00 [FATAL] ...`` splits under _GREP_ROW_RE as
path=``2026-09-02 14`` / line=``30`` / content=``00 [FATAL] ...``. Folding it
hoists the date+hour into a heading and strips it from every row, so the model
receives ``30:00 [FATAL] ...`` and has to rebuild the clock itself. The fold is
byte-reversible, so compact_lossless's inverse-check cannot catch it.
"""

import os

import pytest

from headroom.transforms.lossless_compaction import (
    compact_lossless,
    search_dir_heading,
    search_dir_unheading,
    search_heading,
    search_unheading,
)


def _multi_hour_log() -> str:
    lines = [
        f"2026-09-02 {h:02d}:{m:02d}:10 [INFO] worker heartbeat ok id={m}"
        for h in (14, 15, 16)
        for m in range(60)
    ]
    lines.insert(90, "2026-09-02 14:30:00 [FATAL] node evicted disk full")
    return "\n".join(lines)


def _ruby_logger_log() -> str:
    """Ruby's default ``Logger::Formatter`` at every severity (UNKNOWN prints as ANY)."""
    return "\n".join(
        f"{sev[0]}, [2026-09-02T14:{m:02d}:10.{m:06d} #4321] {sev:>5} -- : request {m} handled"
        for sev in ("DEBUG", "INFO", "WARN", "ERROR", "FATAL", "ANY")
        for m in range(10)
    )


_LONGEST_HOST = ".".join(["h" * 63] * 3 + ["h" * 61])  # 253 chars, the DNS maximum


@pytest.mark.parametrize(
    "sample",
    [
        _multi_hour_log(),
        "\n".join(
            f"Aug 16 11:{m:02d}:22 web-01 systemd[3397]: Starting example-worker.service {m}"
            for m in range(60)
        ),
        "\n".join(f"[15:{m:02d}:53] tool: Bash(cmd {m})" for m in range(60)),
        "\n".join(f"2026-09-02T14:{m:02d}:10 [WARN] latency high {m}" for m in range(60)),
        "\n".join(f"2026/09/02 14:{m:02d}:10 ERROR upstream timeout req={m}" for m in range(60)),
        "\n".join(
            f"2026/09/02 14:{m:02d}:10 [error] 31#31: *{m} connect() failed (111: refused)"
            for m in range(60)
        ),
        "\n".join(
            f"E0902 14:{m:02d}:10.000000       1 reflector.go:{m}] failed to list *v1.Pod"
            for m in range(60)
        ),
        "\n".join(
            f'10.0.0.7 - - [02/Sep/2026:14:{m:02d}:10 +0000] "GET /items/{m} HTTP/1.1" 500 512'
            for m in range(60)
        ),
        "\n".join(
            f'{_LONGEST_HOST} - - [02/Sep/2026:14:{m:02d}:10 +0000] "GET /" 200 5'
            for m in range(60)
        ),
        _ruby_logger_log(),
        "\n".join(
            f"[Wed Sep 02 14:{m:02d}:10.123456 2026] [core:error] [pid 3570:tid 4328] "
            f"[client 10.0.0.7:51{m:02d}] AH00128: File does not exist: /var/www/item{m}"
            for m in range(60)
        ),
        "\n".join(f"Wed Sep  2 14:{m:02d}:10 2026 worker {m} started" for m in range(60)),
        "\n".join(
            f"02-Sep-2026 14:{m:02d}:10.123 SEVERE [http-nio-8080-exec-{m}] "
            "org.apache.catalina.core.StandardWrapperValve.invoke Servlet.service() failed"
            for m in range(60)
        ),
        "\n".join(
            f"\x1b[2m2026-11-17T22:45:{m:02d}.806331Z\x1b[0m \x1b[31mERROR\x1b[0m "
            f"\x1b[2mtlog\x1b[0m\x1b[2m:\x1b[0m upstream timeout req_id={m}"
            for m in range(60)
        ),
        "\n".join(
            f"\x1b[2m15:{m:02d}:53\x1b[0m \x1b[32mINFO\x1b[0m worker heartbeat {m}"
            for m in range(60)
        ),
        "\n".join(
            f"\x1b[38:2:255:0:0m2026-11-17T22:45:{m:02d}Z\x1b[0m \x1b[31mERROR\x1b[0m timeout id={m}"
            for m in range(40)
        ),
    ],
    ids=[
        "iso-datetime",
        "syslog",
        "bracketed-time",
        "iso-T",
        "go-log",
        "nginx-error",
        "klog",
        "access-log",
        "access-log-longest-host",
        "ruby-logger",
        "apache-error",
        "ctime",
        "tomcat",
        "ansi-tracing-subscriber",
        "ansi-bare-clock",
        "ansi-colon-truecolor",
    ],
)
def test_timestamped_logs_are_never_folded(sample: str) -> None:
    assert compact_lossless(sample, "search") == sample


@pytest.mark.parametrize(
    ("path", "row"),
    [
        ("2026/09/02/api.log", "2026/09/02 14:30:{s:02d} ERROR upstream timeout"),
        ("logs/nginx/error.log", "2026/09/02 14:30:{s:02d} [error] 31#31: connect() failed"),
        ("logs/controller.log", "E0902 14:30:{s:02d}.000000       1 reflector.go:100] list failed"),
        ("/var/log/nginx/access.log", '10.0.0.7 - - [02/Sep/2026:14:30:{s:02d} +0000] "GET /" 500'),
        ("log/production.log", "I, [2026-09-02T14:30:{s:02d}.000000 #1]  INFO -- : 200 OK"),
        ("/var/log/apache2/error.log", "[Wed Sep 02 14:30:{s:02d}.123456 2026] [core:error] AH01"),
        ("logs/catalina.out", "02-Sep-2026 14:30:{s:02d}.123 SEVERE [main] startup failed"),
        (
            "logs/service.log",
            "\x1b[2m2026-11-17T22:45:{s:02d}.806331Z\x1b[0m \x1b[31mERROR\x1b[0m timeout",
        ),
    ],
    ids=[
        "go-log",
        "nginx-error",
        "klog",
        "access-log",
        "ruby-logger",
        "apache-error",
        "tomcat",
        "ansi-tracing-subscriber",
    ],
)
def test_grep_rows_over_those_logs_still_fold(path: str, row: str) -> None:
    """``grep -n`` output starts with the file path, so it is not a log row."""
    grep = "\n".join(f"{path}:{i}:{row.format(s=i % 60)}" for i in range(1, 41))
    out = compact_lossless(grep, "search")
    assert len(out) < len(grep)
    assert out.split("\n")[0] == path


def test_fatal_line_keeps_its_full_timestamp() -> None:
    out = compact_lossless(_multi_hour_log(), "search")
    fatal = [line for line in out.split("\n") if "FATAL" in line]
    assert fatal == ["2026-09-02 14:30:00 [FATAL] node evicted disk full"]


def test_colon_form_truecolor_logs_detect_as_build_not_search() -> None:
    """ITU-T T.416 colon-form SGR (``\\x1b[38:2:255:0:0m``) must not hide the
    timestamp from detection or folding, matching the semicolon form."""
    from headroom.transforms.content_detector import ContentType, detect_content_type

    colon = "\n".join(
        f"\x1b[38:2:255:0:0m2026-11-17T22:45:{i:02d}Z\x1b[0m \x1b[31mERROR\x1b[0m timeout id={i}"
        for i in range(40)
    )
    semicolon = colon.replace("38:2:255:0:0", "38;2;255;0;0")

    assert detect_content_type(colon).content_type == ContentType.BUILD_OUTPUT
    assert detect_content_type(semicolon).content_type == ContentType.BUILD_OUTPUT
    # Neither form is folded as grep rows; every full timestamp survives.
    assert compact_lossless(colon, "search") == colon
    assert compact_lossless(semicolon, "search") == semicolon


def test_colon_form_truecolor_level_still_detects() -> None:
    """The level token itself carries colon-form SGR, so detection depends on
    stripping ``\\x1b[38:2:...m`` rather than on the timestamp alone."""
    from headroom.transforms.content_detector import ContentType, detect_content_type

    colon = "\n".join(
        f"2026-11-17T22:45:{i:02d}Z \x1b[38:2:255:0:0mERROR\x1b[0m timeout id={i}"
        for i in range(40)
    )
    plain = colon.replace("\x1b[38:2:255:0:0m", "").replace("\x1b[0m", "")

    assert detect_content_type(plain).content_type == ContentType.BUILD_OUTPUT
    assert detect_content_type(colon).content_type == ContentType.BUILD_OUTPUT
    assert detect_content_type(colon).metadata["error_matches"] == 40
    assert compact_lossless(colon, "search") == colon


def test_genuine_grep_output_still_folds() -> None:
    """The guard must not cost us the real feature."""
    grep = "\n".join(
        f"src/lumina_tray/panel.py:{i}:    def handler_{i}(self): pass" for i in range(40)
    )
    out = compact_lossless(grep, "search")
    assert out != grep
    assert len(out) < len(grep)
    assert out.split("\n")[0] == "src/lumina_tray/panel.py"


def test_env_kill_switch_disables_all_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    grep = "\n".join(
        f"src/lumina_tray/panel.py:{i}:    def handler_{i}(self): pass" for i in range(40)
    )
    monkeypatch.setenv("HEADROOM_LOSSLESS_COMPACTION", "0")
    assert compact_lossless(grep, "search") == grep
    monkeypatch.setenv("HEADROOM_LOSSLESS_COMPACTION", "1")
    assert compact_lossless(grep, "search") != grep


def test_kill_switch_is_read_live_not_cached_at_import() -> None:
    """The proxy hot-syncs runtime env; a cached flag would ignore it."""
    grep = "\n".join(f"src/a.py:{i}:    x = {i}" for i in range(40))
    prior = os.environ.pop("HEADROOM_LOSSLESS_COMPACTION", None)
    try:
        assert compact_lossless(grep, "search") != grep
        os.environ["HEADROOM_LOSSLESS_COMPACTION"] = "off"
        assert compact_lossless(grep, "search") == grep
    finally:
        os.environ.pop("HEADROOM_LOSSLESS_COMPACTION", None)
        if prior is not None:
            os.environ["HEADROOM_LOSSLESS_COMPACTION"] = prior


# --- a clock behind a prefix: folded, but cut before the hour ---
_CLOCK_PREFIXES = {
    "git-blame": "c75ebdee6 (Dev One  2026-07-02 ",
    "java-util-logging": "Nov 24, 2026 ",
    "iso-t": "build-7 2026-09-02T",
    "logfmt-iso": 'time="2026-09-02T',
    "logfmt-clock": "ts=",
    "quoted-clock": 'time="',
    "bracket": "worker[",
    "docker-compose": "web-1  | ",
}


def _prefixed_log(prefix: str, hours: int = 3) -> list[str]:
    return [
        f"{prefix}{h}:{m:02d}:10 record {h}-{m}" for h in range(9, 9 + hours) for m in range(60)
    ]


@pytest.mark.parametrize("prefix", _CLOCK_PREFIXES.values(), ids=_CLOCK_PREFIXES)
def test_clock_behind_a_prefix_is_not_split(prefix: str) -> None:
    lines = _prefixed_log(prefix)
    text = "\n".join(lines)
    out = compact_lossless(text, "search")
    # One heading for all three hours, and every row starts with its whole clock.
    assert out.split("\n") == [prefix] + [line[len(prefix) :] for line in lines]
    assert search_unheading(out, clocks=True) == text


def test_a_clock_row_that_shares_its_prefix_with_neither_neighbour_stays_whole() -> None:
    a, b = _prefixed_log("worker[", 1), _prefixed_log("db[", 1)
    text = "\n".join(line for pair in zip(a, b) for line in pair)
    assert search_heading(text, clocks=True) == text
    # Cut at the first colon instead, each line gets a heading of its own: no smaller.
    assert len(search_heading(text)) == len(text)
    assert compact_lossless(text, "search") == text
    text = "\n".join([b[0], *a[:3], b[1], *a[3:6]])
    out = search_heading(text, clocks=True)
    group = [["worker[", *(line[7:] for line in lines)] for lines in (a[:3], a[3:6])]
    assert out.split("\n") == [b[0], *group[0], b[1], *group[1]]
    assert search_unheading(out, clocks=True) == text


def test_clock_headings_and_grep_headings_mix() -> None:
    grep = [f"src/app.py:{n}:30:10 is the row's own text" for n in (14, 15, 16)]
    text = "\n".join(
        [*_prefixed_log("ts=", 1)[:3], *grep, *_prefixed_log("worker[", 1)[:3], "plain"]
    )
    out = search_heading(text, clocks=True)
    assert out.split("\n")[4:8] == ["src/app.py", *(line.split(":", 1)[1] for line in grep)]
    assert search_unheading(out, clocks=True) == text


def test_search_heading_without_clocks_cuts_at_the_first_colon() -> None:
    text = "\n".join(_prefixed_log("worker[", 1)[:3])
    out = search_heading(text)
    assert out == "worker[9\n00:10 record 9-0\n01:10 record 9-1\n02:10 record 9-2"
    assert search_unheading(out) == text
    # Without clocks it is main's fold, a grep row that would read as a clock included.
    rows = "ts=:10:30:10 x\nts=:11:30:10 y"
    assert search_heading(rows) == "ts=\n10:30:10 x\n11:30:10 y"
    assert search_unheading(search_heading(rows)) == rows
    assert search_heading("ts=:1:x\nts=:2:y") == "ts=\n1:x\n2:y"
    # Only clocks=True reads a row under a clock heading as a clock, or a row that
    # kept its ":" as one that needs none added; a ":" line that is no clock stays.
    assert search_unheading("ts=\n:10:30:10 x", clocks=True) == "ts=:10:30:10 x"
    assert search_unheading("ts=\n:10:30:10 x") == "ts=\n:10:30:10 x"
    assert search_unheading("ts=\n:x", clocks=True) == "ts=\n:x"
    assert search_unheading("notes=\n14:30:10 x") == "notes=:14:30:10 x"
    assert search_unheading("notes=\n14:30:10 x", clocks=True) == "notes=14:30:10 x"
    assert search_unheading("notes=\n14:x", clocks=True) == "notes=:14:x"
    assert search_unheading("notes\n14:30:10 x", clocks=True) == "notes:14:30:10 x"


_CLOCK_LIKE_FILES = [
    "results,14",
    "my notes 14",
    "ts=14",
    "x[14",
    'say "14',
    "run 2026-11-24 14",
    "app-2026-09-02T14",
    "a, 2026 9",
]


@pytest.mark.parametrize("path", _CLOCK_LIKE_FILES)
@pytest.mark.parametrize("block", [1, 2, 5], ids=["alternating", "pairs", "blocks"])
def test_mixed_rows_of_a_file_named_like_a_clock_fold_by_file(path: str, block: int) -> None:
    """One row that is no clock shows the path is a file, so it folds as it always did."""
    rows = ["10 items" if (i // block) % 2 == 0 else "normal text" for i in range(50)]
    grep = "\n".join(f"{path}:{10 + i}:{row} {i}" for i, row in enumerate(rows))
    out = compact_lossless(grep, "search")
    assert out == search_heading(grep)
    assert out.split("\n")[0] == path
    assert len(out) < len(grep)
    assert search_unheading(out) == grep


@pytest.mark.parametrize(
    ("path", "content", "lines"),
    [
        ("logs/2026/11/24", "30 items", range(15, 55)),
        ("chunk12", "30 files", range(15, 55)),
        ("part-7", "45 rows", range(15, 55)),
        ("my notes 14", "30 items", range(15, 55)),  # a bare space opens no clock
        ("results,14", "30 items", range(15, 55)),
        ("at 2026-11-24 14", "75 items", range(15, 55)),  # 75 is not a second
        ("at 2026-11-24 14", "105 items", range(15, 55)),
        ("at 2026-11-24 14", "10 items", range(1, 10)),  # a one-digit minute is not a clock
        ("at 2026-11-24 3", "30 items", range(60, 100)),  # 60 and up is not a minute
        ("at 2026-11-24 141", "30 items", range(15, 55)),  # three digits are not an hour
        ("at 26-11-24 14", "30 items", range(15, 55)),  # not an ISO date
        ("v1.2026 14", "30 items", range(15, 55)),  # a year follows ", "
        ("REPORT14", "30 items", range(15, 55)),  # a T opens a clock only after a date
    ],
)
def test_grep_rows_that_only_resemble_a_clock_fold_by_path(path, content, lines) -> None:
    grep = "\n".join(f"{path}:{lines[i % len(lines)]}:{content}" for i in range(40))
    out = compact_lossless(grep, "search")
    assert out == search_heading(grep)
    assert out.split("\n")[0] == path


@pytest.mark.parametrize("prefix", ["host-1 ", "svc (", "a,b,"])
def test_other_prefixes_fold_as_before(prefix: str) -> None:
    text = "\n".join(_prefixed_log(prefix))
    assert compact_lossless(text, "search") == search_heading(text)


@pytest.mark.parametrize("prefix", ["host-1 ", "svc (", "a "])
def test_a_clock_with_no_opener_is_cut_as_on_main_where_other_clocks_fold(prefix: str) -> None:
    other = _prefixed_log(prefix, 1)
    text = "\n".join(_prefixed_log("ts=", 1) + other)
    out = compact_lossless(text, "search")
    assert out.split("\n")[0] == "ts="
    assert out.endswith("\n" + search_heading("\n".join(other)))
    assert search_unheading(out, clocks=True) == text


def test_main_s_cut_is_taken_when_keeping_the_clock_whole_saves_nothing() -> None:
    # Under the one-character heading `=`, the whole clocks save nothing (23 of 23);
    # main's cut under `=14` does (19).
    text = "=14:10:10 a\n=14:11:10 b"
    assert len(search_heading(text, clocks=True)) == len(text)
    assert compact_lossless(text, "search") == search_heading(text) == "=14\n10:10 a\n11:10 b"


def test_main_s_cut_folds_a_grep_row_that_reads_as_a_clock_when_its_colon_saves_nothing() -> None:
    # Under the one-character heading `=`, rows that keep their ":" save nothing, so
    # main's fold is taken (`=` over `10:30:10 a`): unfolded, the rows would go on to
    # the lossy search compressor.
    text = "=:10:30:10 a\n=:11:30:10 b"
    assert len(search_heading(text, clocks=True)) == len(text)
    out = compact_lossless(text, "search")
    assert out == search_heading(text) == "=\n10:30:10 a\n11:30:10 b"
    assert search_unheading(out) == text


def test_a_row_before_a_plain_line_that_reads_as_a_kept_colon_stays_whole() -> None:
    # `:12:00:00 note` is a plain line; right after the `ts=` group it would read as one
    # of its rows, so the row before it closes the group.
    clocks = [f"ts=1{h}:30:10 r{h}" for h in range(5)]
    text = "\n".join([*clocks, ":12:00:00 note"])
    out = compact_lossless(text, "search")
    assert out.split("\n")[0] == "ts="
    assert out.split("\n")[-2:] == ["ts=14:30:10 r4", ":12:00:00 note"]
    assert search_unheading(out, clocks=True) == text
    # A heading that opens no clock reads no such line as its row: nothing to close.
    other = "src/a.py:1:x\nsrc/a.py:2:y\n:12:00:00 note"
    assert search_heading(other, clocks=True) == search_heading(other)
    # Nor does any heading without clocks.
    plain = "ts=:1:x\nts=:2:y\n:12:00:00 note"
    assert search_heading(plain) == "ts=\n1:x\n2:y\n:12:00:00 note"


def test_where_the_clock_fold_cannot_be_read_back_main_s_cut_folds_the_rest() -> None:
    # `time="` then `:8:48:02 y` are plain lines that a clock reading joins, so no
    # clock fold is exact here. Main's fold is taken, every grep row included.
    ambiguous = ["ts=:10:30:10 r1", "ts=:11:30:10 r2"]
    rows = [f"src/app.py:{n}:match {n}" for n in range(1, 30)]
    text = "\n".join([*ambiguous, 'time="', ":8:48:02 y", *rows])
    out = compact_lossless(text, "search")
    assert out == search_heading(text)
    assert out.split("\n")[:3] == ["ts=", "10:30:10 r1", "11:30:10 r2"]
    assert search_unheading(out) == text


@pytest.mark.parametrize("pair", [["x=", ":10:30:10 y"], ['time="', ":9:05:01 z"]])
def test_plain_lines_that_look_like_a_kept_colon_do_not_stop_main_s_fold(pair) -> None:
    # Two plain lines, not a grep row: a clock reading would join them, so the
    # clock-aware fold is not exact, but main's fold of the grep rows is still taken.
    text = "\n".join([*pair, *(f"src/app.py:{n}:match {n}" for n in range(1, 30))])
    out = compact_lossless(text, "search")
    assert out == search_heading(text)
    assert search_unheading(out) == text


def test_main_s_cut_is_not_taken_when_it_does_not_read_back() -> None:
    # `report` then `10:30:10 started` would read as a heading over its row, so main's
    # cut of the grep rows above them is not exact; the directory fold is taken.
    rows = [f"src/a.py:{n}:match {n}" for n in range(1, 20)]
    text = "\n".join([*rows, "report", "10:30:10 started"])
    assert search_unheading(search_heading(text)) != text
    assert search_dir_unheading(compact_lossless(text, "search")) == text


def test_numbered_file_matches_shaped_like_clocks_fold_as_on_main() -> None:
    # `grep -nH '^10 record' report14 report`: `report14:30:10 record 30` is line 30
    # of report14, not a clock, and it folds by file as on main.
    rows = [f"report14:{n}:10 record {n}" for n in range(10, 55)]
    text = "\n".join([*rows, "report:3:10 record a", "report:9:10 record b"])
    out = compact_lossless(text, "search")
    assert out == search_heading(text)
    assert out.split("\n")[0] == "report14"
    assert search_unheading(out, clocks=True) == search_unheading(out) == text


def test_native_ripgrep_headings_read_as_on_main() -> None:
    # `rg --heading -n match` over a file named `ts=:` heads its rows with `ts=:`.
    native = "ts=:\n1:match one\n2:match two"
    rows = "ts=::1:match one\nts=::2:match two"
    assert search_unheading(native) == search_unheading(native, clocks=True) == rows
    # The fold of `rg --no-heading -n match` over a file named `ts=` reads as rg's own
    # heading for that file, and not as the one for `ts=:`.
    grep = "ts=:1:match one\nts=:2:match two"
    out = compact_lossless(grep, "search")
    assert out == "ts=\n1:match one\n2:match two"
    assert search_unheading(out) == search_unheading(out, clocks=True) == grep


def test_when_no_clock_stays_whole_the_cut_competes_as_on_main() -> None:
    # The svc rows open no clock and each src row has a file of its own, so keeping
    # clocks whole saves nothing. The directory fold would; main's cut saves more.
    text = "\n".join([f"src/m{i}.py:1:x" for i in range(5)] + _prefixed_log("svc (", 1))
    assert len(search_dir_heading(text)) < len(text)
    assert compact_lossless(text, "search") == search_heading(text)


@pytest.mark.parametrize("path", ["ts=", "worker[", "web-1  | ", 'say "', "bak 2026-09-02T"])
def test_a_clock_log_and_a_grep_of_a_file_named_like_its_prefix_fold_apart(path: str) -> None:
    # Headed `ts=`, the rows of `ts=:10:30:10 record` (line 10 of a file named `ts=`)
    # would print exactly what the clock fold of `ts=10:30:10 record` prints. The
    # grep rows keep their ":", which no clock row or ripgrep row starts with, so
    # both still fold and the output tells them apart.
    log = "\n".join(f"{path}{h}:30:10 record" for h in range(10, 24))
    grep = "\n".join(f"{path}:{n}:30:10 record" for n in range(10, 24))
    out_log, out_grep = compact_lossless(log, "search"), compact_lossless(grep, "search")
    assert out_log.split("\n")[0] == out_grep.split("\n")[0] == path
    assert out_grep.split("\n")[1:] == [":" + row for row in out_log.split("\n")[1:]]
    assert len(out_grep) < len(grep)
    assert search_unheading(out_log, clocks=True) == log
    assert search_unheading(out_grep, clocks=True) == grep


@pytest.mark.parametrize("path", ["BUILD_REPORT", "notes ", "a=b.txt", "x[1].log"])
def test_rows_shaped_like_a_clock_fold_by_path_when_the_file_name_opens_none(path: str) -> None:
    grep = "\n".join(f"{path}:{n}:30:10 record" for n in range(10, 40))
    out = compact_lossless(grep, "search")
    assert out == search_heading(grep)
    assert out.split("\n")[0] == path


@pytest.mark.parametrize("path", ["ts=", "worker[", "web-1  | "])
def test_a_file_named_like_a_prefix_folds_by_path_as_on_main(path: str) -> None:
    grep = "\n".join(f"{path}:{n}:normal text" for n in range(10, 40))
    out = compact_lossless(grep, "search")
    assert out == search_heading(grep)
    assert out.split("\n")[0] == path
    assert search_unheading(out, clocks=True) == search_unheading(out) == grep


def test_a_lone_grep_row_shaped_like_a_clock_stays_whole_and_the_rest_still_folds() -> None:
    text = "\n".join([*_prefixed_log("worker[", 1), "notes=:14:30:10 x"])
    out = compact_lossless(text, "search")
    assert out.split("\n")[0] == "worker["
    assert out.split("\n")[-1] == "notes=:14:30:10 x"
    assert search_unheading(out, clocks=True) == text
