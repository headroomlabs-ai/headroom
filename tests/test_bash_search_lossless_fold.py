# ruff: noqa: E402 — test sections import after helper/setup code by design.
"""Bash-search lossless fold.

`bash` is not an excluded tool, so its output normally takes the lossy strategy
path. But a read-only search run through it (grep/rg/git grep) produces byte-
losslessly foldable output — the router detects the *command* and folds it with
the same ripgrep --heading transform excluded Grep gets, instead of lossy
compression. Non-search bash commands (cat/build/mutate) are untouched.
"""

from __future__ import annotations

import json
import tracemalloc

import pytest

from headroom.providers import OpenAIProvider
from headroom.tokenizer import Tokenizer
from headroom.transforms.content_detector import ContentType
from headroom.transforms.content_router import (
    ContentRouter,
    ContentRouterConfig,
    _bash_command_is_search,
    _bash_command_lists_files,
    _bash_program,
    _detect_content,
)
from headroom.transforms.lossless_compaction import (
    expand_runs,
    search_heading,
    search_unheading,
)

SEARCH = frozenset({"grep", "egrep", "fgrep", "rg", "ripgrep", "ag", "ack"})
GREP = "".join(
    f"src/module_{f}.py:{ln * 3}:matched occurrence with some real content here\n"
    for f in range(6)
    for ln in range(15)
)
CODE = "def foo(x):\n    return x + 1\n\nclass Bar:\n    value = 42\n" * 30


@pytest.fixture
def tokenizer():
    provider = OpenAIProvider()
    return Tokenizer(provider.get_token_counter("gpt-4o"), "gpt-4o")


# --- command parsing: peel wrappers, detect search programs ---


@pytest.mark.parametrize(
    "command",
    [
        "grep -rn foo .",
        "rtk grep def headroom/transforms",  # the user's token-proxy wrapper
        "rg --heading pattern src/",
        "git grep -n TODO",
        "sudo grep root /etc/passwd",
        "timeout 30 rg foo",  # wrapper takes a numeric arg
        "FOO=1 BAR=2 grep foo",  # env assignments
        "/usr/bin/grep -rn foo .",  # absolute path
        'bash -lc "grep -rn foo ."',  # Codex-style shell -c
        "nice -n 5 ack pattern",  # wrapper with option arg
        "cd repo \\\n  && rg -n TODO",  # a line continued before "&&"
    ],
)
def test_detects_search_commands(command):
    assert _bash_command_is_search(command, SEARCH) is True


@pytest.mark.parametrize(
    "command",
    [
        "cat headroom/server.py",
        "cargo test",
        "pytest tests/ -x",
        "git diff HEAD~1",  # diff, NOT search
        "echo grep",  # echo, not a real grep
        "python script.py",
        "rm -rf build",
        "ls -la",
    ],
)
def test_ignores_non_search_commands(command):
    assert _bash_command_is_search(command, SEARCH) is False


def test_bash_program_peels_wrappers():
    assert _bash_program("rtk grep foo")[0] == "grep"
    assert _bash_program("timeout 30 rg x")[0] == "rg"
    assert _bash_program("FOO=1 /usr/bin/grep y")[0] == "grep"
    assert _bash_program("")[0] == ""


# --- end-to-end through the router (both wire formats) ---


def _openai(command: str, content: str, tokenizer, config=None):
    router = ContentRouter(config or ContentRouterConfig())
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": content},
    ]
    result = router.apply(messages, tokenizer, compress_user_messages=True)
    return result.messages[1]["content"], result.transforms_applied


def _anthropic(command: str, content: str, tokenizer, config=None):
    router = ContentRouter(config or ContentRouterConfig())
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": command}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}],
        },
    ]
    result = router.apply(messages, tokenizer, compress_user_messages=True)
    return result.messages[1]["content"][0]["content"], result.transforms_applied


def test_openai_bash_grep_folds_and_recovers(tokenizer):
    out, transforms = _openai("grep -rn foo .", GREP, tokenizer)
    assert "router:bash:lossless_search" in transforms
    assert len(out) < len(GREP)
    assert search_unheading(out) == GREP  # byte-exact


def test_anthropic_bash_rtk_grep_folds_and_recovers(tokenizer):
    out, transforms = _anthropic("rtk grep foo headroom/", GREP, tokenizer)
    assert "router:bash:lossless_search" in transforms
    assert search_unheading(out) == GREP


def test_non_search_bash_command_not_folded(tokenizer):
    # `cat` is not a search — must NOT take the bash-search fold.
    _out, transforms = _openai("cat headroom/server.py", GREP, tokenizer)
    assert "router:bash:lossless_search" not in transforms


def test_source_output_from_search_command_untouched(tokenizer):
    # Command is a search, but the output isn't path:line:content — the
    # reversibility guard makes compact_lossless return it unchanged.
    out, transforms = _openai("grep -l foo", CODE, tokenizer)
    assert "router:bash:lossless_search" not in transforms
    assert out == CODE


GO_LOG = "".join(
    f"2026/09/02 14:{30 + i // 60:02d}:{i % 60:02d} ERROR handler: upstream timeout req={i}\n"
    for i in range(40)
)


@pytest.mark.parametrize("command", ["grep ERROR /var/log/api.log", "cat /var/log/api.log"])
def test_go_log_keeps_its_timestamps(command, tokenizer):
    # Split as path:line:content, `2026/09/02 14:30:00 ...` would fold into a
    # `2026/09/02 14` header over `30:00 ...` rows. `cat` reaches the search
    # fold through the router's lossless-first stage, `grep` through the
    # bash-search fold.
    out, transforms = _anthropic(command, GO_LOG, tokenizer)
    assert "router:bash:lossless_search" not in transforms
    assert "router:tool_result:lossless_search" not in transforms
    assert "2026/09/02 14" not in out.split("\n")


TOMCAT_LOG = "\n".join(
    f"02-Sep-2026 14:{i // 60:02d}:{i % 60:02d}.123 INFO [main] "
    f"org.apache.catalina.core.ContainerBase response resource_{i:04d} handled successfully"
    for i in range(240)
)


# `grep -A1`: 12 groups of 19 matches plus one context row, with an unmatched
# row skipped between groups and grep's `--` separator printed there.
TOMCAT_CONTEXT = "\n--\n".join(
    "\n".join(TOMCAT_LOG.split("\n")[g * 20 : g * 20 + 20]) for g in range(12)
)

JAVA_FRAME = (
    "\tat org.apache.catalina.core.StandardWrapperValve.invoke(StandardWrapperValve.java:199)"
)

# Same `grep -A1` output, but one context row is a stack frame, not a log row.
_context_rows = TOMCAT_CONTEXT.split("\n")
_context_rows[19] = JAVA_FRAME
TOMCAT_FRAME_CONTEXT = "\n".join(_context_rows)


def _openai_text_blocks(command: str, content: str, tokenizer, config=None):
    # Some OpenAI-compatible clients send tool output as a list of text blocks.
    out, transforms = _openai(command, [{"type": "text", "text": content}], tokenizer, config)
    return out[0]["text"], transforms


def _openai_split_text_blocks(command: str, content: str, tokenizer, config=None):
    # Two text blocks, the second starting halfway through the second row.
    cut = content.index("\n") + 1 + 20
    blocks = [{"type": "text", "text": content[:cut]}, {"type": "text", "text": content[cut:]}]
    out, transforms = _openai(command, blocks, tokenizer, config)
    return "".join(block["text"] for block in out), transforms


@pytest.mark.parametrize(
    "send", [_openai, _anthropic, _openai_text_blocks, _openai_split_text_blocks]
)
@pytest.mark.parametrize(
    "command, output",
    [
        pytest.param("grep INFO logs/catalina.out", TOMCAT_LOG, id="matches"),
        pytest.param("grep -A1 matched logs/catalina.out", TOMCAT_CONTEXT, id="context"),
        pytest.param(
            "grep -A1 matched logs/catalina.out", TOMCAT_FRAME_CONTEXT, id="context-stack-frame"
        ),
        pytest.param(
            "grep -A1 matched logs/catalina.out",
            TOMCAT_CONTEXT.replace("\n", "\r\n"),
            id="context-crlf",
        ),
    ],
)
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(lambda: ContentRouterConfig(ccr_inject_marker=False), id="no-ccr"),
        pytest.param(
            lambda: ContentRouterConfig(ccr_enabled=False, ccr_inject_marker=False),
            id="ccr-disabled",
        ),
    ],
)
def test_timestamped_search_stays_whole_without_ccr(send, command, output, config, tokenizer):
    # Timestamp rows are not path:line:content, so the search fold leaves them
    # to the log compressor. Without a retrieval marker the dropped rows could
    # not be fetched back, so the matches must reach the model as they are.
    out, transforms = send(command, output, tokenizer, config())
    assert "router:bash:search_verbatim" in transforms
    assert out == output


@pytest.mark.parametrize("ccr_enabled", [True, False], ids=["no-ccr", "ccr-disabled"])
@pytest.mark.parametrize(
    "tail",
    # An unindented throwable header fails the whole-result check, so the
    # second block must still qualify on its own.
    [JAVA_FRAME, "java.lang.IllegalStateException: unexpected state"],
    ids=["stack-frame", "throwable-header"],
)
def test_text_blocks_with_stack_frame_stay_whole_without_ccr(tail, ccr_enabled, tokenizer):
    # First block: one log row and its stack frame. Second block: the other
    # 240 matches. Neither block may be shrunk on its own.
    first = TOMCAT_LOG.split("\n")[0] + "\n" + tail + "\n"
    blocks = [{"type": "text", "text": first}, {"type": "text", "text": TOMCAT_LOG}]
    config = ContentRouterConfig(ccr_enabled=ccr_enabled, ccr_inject_marker=False)
    out, transforms = _openai("grep INFO logs/catalina.out", blocks, tokenizer, config)
    assert "router:bash:search_verbatim" in transforms
    assert [block["text"] for block in out] == [first, TOMCAT_LOG]


@pytest.mark.parametrize("ccr_enabled", [True, False], ids=["no-ccr", "ccr-disabled"])
def test_text_block_starting_mid_row_after_throwable_header_stays_whole(ccr_enabled, tokenizer):
    # The throwable header fails the whole-result check, and the second block
    # starts inside a row, so only its complete rows can be judged.
    first_row, rest = TOMCAT_LOG.split("\n", 1)
    first = first_row + "\njava.lang.IllegalStateException: unexpected state\n" + rest[:20]
    blocks = [{"type": "text", "text": first}, {"type": "text", "text": rest[20:]}]
    config = ContentRouterConfig(ccr_enabled=ccr_enabled, ccr_inject_marker=False)
    out, transforms = _openai("grep INFO logs/catalina.out", blocks, tokenizer, config)
    assert "router:bash:search_verbatim" in transforms
    assert [block["text"] for block in out] == [first, rest[20:]]


@pytest.mark.parametrize("ccr_enabled", [True, False], ids=["no-ccr", "ccr-disabled"])
def test_text_block_starting_on_a_row_after_unterminated_block_stays_whole(ccr_enabled, tokenizer):
    # The first block ends without a newline, but the second starts on a whole
    # row, so its first row must not be skipped as the tail of another row.
    rows = TOMCAT_LOG.split("\n")
    first = rows[0] + "\njava.lang.IllegalStateException: unexpected state"
    second = "\n".join([rows[1], JAVA_FRAME, *rows[2:]])
    blocks = [{"type": "text", "text": first}, {"type": "text", "text": second}]
    config = ContentRouterConfig(ccr_enabled=ccr_enabled, ccr_inject_marker=False)
    out, transforms = _openai("grep INFO logs/catalina.out", blocks, tokenizer, config)
    assert "router:bash:search_verbatim" in transforms
    assert [block["text"] for block in out] == [first, second]


@pytest.mark.parametrize("ccr_enabled", [True, False], ids=["no-ccr", "ccr-disabled"])
def test_text_block_whose_sample_is_filled_by_a_partial_row_and_frames_stays_whole(
    ccr_enabled, tokenizer
):
    # Each 100-row sample holds one complete log row and its stack frames. The
    # second block only reaches its next match once the partial first row is
    # skipped.
    rows = TOMCAT_LOG.split("\n")
    first = "\n".join([rows[0], *[JAVA_FRAME] * 99, rows[1][:20]])
    second = "\n".join([rows[1][20:], rows[2], *[JAVA_FRAME] * 98, *rows[3:]])
    blocks = [{"type": "text", "text": first}, {"type": "text", "text": second}]
    config = ContentRouterConfig(ccr_enabled=ccr_enabled, ccr_inject_marker=False)
    out, transforms = _openai("grep -A99 INFO logs/catalina.out", blocks, tokenizer, config)
    assert "router:bash:search_verbatim" in transforms
    assert out[1]["text"] == second


_tomcat_rows = TOMCAT_LOG.split("\n")


@pytest.mark.parametrize("send", [_openai, _anthropic, _openai_text_blocks])
@pytest.mark.parametrize(
    "command, output",
    [
        # Context rows after match 19 that are neither log rows nor stack frames.
        pytest.param(
            "grep -A1 INFO logs/catalina.out",
            "\n".join(
                [
                    *_tomcat_rows[:19],
                    "java.lang.IllegalStateException: unexpected state",
                    "request handled by worker 7",
                    *_tomcat_rows[19:],
                ]
            ),
            id="after-context",
        ),
        # A stack frame printed as context before the first match.
        pytest.param(
            "grep -B1 INFO logs/catalina.out",
            "\n".join([JAVA_FRAME, *_tomcat_rows]),
            id="before-context",
        ),
    ],
)
def test_timestamped_search_with_context_rows_stays_whole_without_ccr(
    send, command, output, tokenizer
):
    config = ContentRouterConfig(ccr_enabled=False, ccr_inject_marker=False)
    out, transforms = send(command, output, tokenizer, config)
    assert "router:bash:search_verbatim" in transforms
    assert out == output


def test_lossless_mode_still_folds_repeated_timestamped_matches(tokenizer):
    # Lossless mode has no markers either, but it never compresses lossily,
    # so its reversible run fold must still get the chance to shrink repeats.
    repeated = "\n".join(
        "02-Sep-2026 14:00:00.123 INFO [main] org.apache.catalina.core.ContainerBase handled"
        for _ in range(100)
    )
    out, transforms = _openai(
        "grep INFO logs/catalina.out", repeated, tokenizer, ContentRouterConfig(lossless=True)
    )
    assert "router:bash:search_verbatim" not in transforms
    assert len(out) < len(repeated)
    assert expand_runs(out) == repeated


def _route(command, text, ccr, tokenizer):
    """The default lossy router with no relevance context."""
    config = ContentRouterConfig()
    config.ccr_enabled = config.ccr_inject_marker = ccr
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": command}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}],
        },
    ]
    result = ContentRouter(config).apply(messages, tokenizer, compress_user_messages=True)
    return result.messages[1]["content"][0]["content"], result.transforms_applied


_PREFIXED_CLOCKS = {
    "git-blame": "c75ebdee6 (Dev One  2026-07-02 {} -0700) value = ",
    "java-util-logging": "Nov 24, 2026 {} AM com.example.Order.",
    "bracket": "worker[{}] heartbeat ",
    "logfmt-clock": "ts={} level=info msg=handled ",
    "logfmt-iso": 'time="2026-09-02T{}Z" level=info msg=handled ',
    "docker-compose": "web-1  | {} GET /health 200 ",
}


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
@pytest.mark.parametrize("command", ["grep record app.log", "cat app.log"])
@pytest.mark.parametrize("row", _PREFIXED_CLOCKS.values(), ids=_PREFIXED_CLOCKS)
def test_prefixed_clock_records_survive_the_lossy_router(row, command, ccr, tokenizer):
    # Only the fold keeps these rows out of the search and log compressors, so a
    # fold that refused them would drop records.
    clocks = [f"{10 + i // 60}:{i % 60:02d}:10" for i in range(240)]
    text = "".join(f"{row.format(clock)}record_{i:03}\n" for i, clock in enumerate(clocks))
    out, transforms = _route(command, text, ccr, tokenizer)
    assert any(t.endswith(":lossless_search") for t in transforms)
    assert search_unheading(out, clocks=True) == text
    assert [c for c in clocks if c not in out] == []


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
def test_java_log_that_the_python_detector_calls_tabular_keeps_every_clock(
    ccr, tokenizer, monkeypatch
):
    # The Python detector (no ONNX Runtime, or Windows) takes the comma in
    # `Nov 24, 2026` for a CSV delimiter. The tabular compressor then competes
    # with the search fold, and keeps only a sample of the records.
    monkeypatch.setenv("HEADROOM_DETECT_BACKEND", "python")
    row = _PREFIXED_CLOCKS["java-util-logging"]
    clocks = [f"{10 + i // 60}:{i % 60:02d}:10" for i in range(240)]
    text = "".join(f"{row.format(clock)}record_{i:03}\n" for i, clock in enumerate(clocks))
    assert _detect_content(text).content_type is ContentType.TABULAR
    out, transforms = _route("cat app.log", text, ccr, tokenizer)
    assert any(t.endswith(":lossless_search") for t in transforms), transforms
    assert search_unheading(out, clocks=True) == text


class _KeepEveryWordKompress:
    """A loaded Kompress whose pass keeps every word: it drops only the final
    newline of what it is given."""

    def is_ready(self) -> bool:
        return True

    def is_loading(self) -> bool:
        return False

    def compress(self, content, *args, **kwargs):
        from headroom.transforms.kompress_compressor import KompressResult

        kept = content.rstrip("\n")
        return KompressResult(kept, content, len(content), len(kept), 1.0)


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
def test_a_relevance_split_weaker_than_the_fold_does_not_displace_it(ccr, tokenizer, monkeypatch):
    # `cat` output goes through the strategy dispatch, where the relevance
    # split sends the low-relevance records to Kompress. For these logfmt rows
    # its candidate beats `compact_lossless` of the block, which does not fold
    # them, but saves less than the search fold, so the fold must ship.
    row = _PREFIXED_CLOCKS["logfmt-iso"]
    candidates: list[str | None] = []
    split = ContentRouter._relevance_split_compress

    def spy(self, content, kind, query):
        candidates.append(split(self, content, kind, query))
        return candidates[-1]

    monkeypatch.setattr(ContentRouter, "_get_kompress", lambda self: _KeepEveryWordKompress())
    monkeypatch.setattr(ContentRouter, "_relevance_split_compress", spy)
    clocks = [f"{10 + i // 60}:{i % 60:02d}:10" for i in range(240)]
    text = "".join(f"{row.format(clock)}record_{i:03}\n" for i, clock in enumerate(clocks))
    out, transforms = _route("cat app.log", text, ccr, tokenizer)
    assert [c for c in candidates if c is not None], "no split candidate was made"
    assert any(t.endswith(":lossless_search") for t in transforms), transforms
    assert search_unheading(out, clocks=True) == text


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
@pytest.mark.parametrize("command", ["grep record app.log", "cat app.log"])
@pytest.mark.parametrize("row", _PREFIXED_CLOCKS.values(), ids=_PREFIXED_CLOCKS)
def test_a_ready_kompress_that_keeps_every_word_does_not_displace_the_fold(
    row, command, ccr, tokenizer, monkeypatch
):
    # With Kompress loaded, the relevance split sends the low-relevance records
    # through it. A Kompress pass that keeps every word (here it drops only the
    # final newline) saves less than the search fold, so the fold must ship.
    from headroom.transforms import kompress_compressor as kc

    def keep_every_word(self, content, *args, **kwargs):
        kept = content.rstrip("\n")
        return kc.KompressResult(kept, content, len(content), len(kept), 1.0)

    monkeypatch.setattr(kc.KompressCompressor, "is_ready", lambda self: True)
    monkeypatch.setattr(kc.KompressCompressor, "compress", keep_every_word)
    clocks = [f"{10 + i // 60}:{i % 60:02d}:10" for i in range(240)]
    text = "".join(f"{row.format(clock)}record_{i:03}\n" for i, clock in enumerate(clocks))
    out, transforms = _route(command, text, ccr, tokenizer)
    assert any(t.endswith(":lossless_search") for t in transforms), transforms
    assert search_unheading(out, clocks=True) == text


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
@pytest.mark.parametrize("path", ["results,14", "my notes 14", "ts=14", "x[14"])
def test_mixed_matches_of_a_file_named_like_a_clock_survive_the_lossy_router(path, ccr, tokenizer):
    # Every other match looks like the rest of a clock (`ts=14:30:10 items`).
    text = "".join(
        f"{path}:{10 + i % 50}:{'normal text' if i % 2 else '10 items'} record_{i:03}\n"
        for i in range(240)
    )
    out, transforms = _route("grep -n record .", text, ccr, tokenizer)
    assert "router:bash:lossless_search" in transforms
    assert search_unheading(out) == text


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
@pytest.mark.parametrize("path", ["ts=", "worker[", "web-1  | "])
def test_matches_of_a_file_named_like_a_clock_prefix_survive_the_lossy_router(path, ccr, tokenizer):
    # Every match reads like a clock (`ts=:10:30:10`); folded under `ts=` with each row
    # keeping its ":", they still stay out of the lossy search compressor, as on main.
    text = "".join(f"{path}:{n}:{n % 60:02d}:10 record_{n:03}\n" for n in range(1, 100))
    out, transforms = _route("grep -rn record .", text, ccr, tokenizer)
    assert "router:bash:lossless_search" in transforms
    assert out.split("\n")[0] == path
    assert out.split("\n")[1].startswith(":1:")
    assert search_unheading(out, clocks=True) == text


def _grep_after_one(path, lines, word):
    """GNU ``grep -nH -A1 word path``."""
    out, printed = [], 0
    for n, line in enumerate(lines, 1):
        match = word in line
        if not match and not (n > 1 and word in lines[n - 2]):
            continue
        if printed and n > printed + 1:
            out.append("--")
        sep = ":" if match else "-"
        out.append(f"{path}{sep}{n}{sep}{line}")
        printed = n
    return "".join(f"{row}\n" for row in out)


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
@pytest.mark.parametrize("path", ["[", "=", '"'])
def test_paired_clock_shaped_matches_survive_the_lossy_router(path, ccr, tokenizer):
    # `grep -nH -A1 match '['`: two matches per group, each reading like a clock
    # (`[:14:30:10 match`). Kept whole, a pair under a one-character heading saves
    # nothing, so main's fold is taken and no match reaches the lossy compressor.
    lines = [
        f"30:10 match {i} " + "payload " * 12
        if i >= 10 and i % 4 in (2, 3)
        else f"context {i} " + "context " * 12
        for i in range(1, 100)
    ]
    text = _grep_after_one(path, lines, "match")
    assert compact_lossless(text, "search") == search_heading(text)
    out, transforms = _route(f"grep -nH -A1 match '{path}'", text, ccr, tokenizer)
    assert "router:bash:lossless_search" in transforms
    assert search_unheading(out) == text
    assert [n for n in range(10, 100) if n % 4 in (2, 3) and f"match {n} " not in out] == []


# ---- path-listing fold (find/ls -1/rg -l): fold repeated parent dirs ----
from headroom.transforms.lossless_compaction import (
    compact_lossless as _cl,
)
from headroom.transforms.lossless_compaction import (
    path_heading as _ph,
)
from headroom.transforms.lossless_compaction import (
    path_unheading as _puh,
)


def test_path_fold_roundtrip_and_shrinks_pure_list():
    c = "./suma/apps/ext/core.py\n./suma/apps/ext/dao.py\n./suma/apps/other/x.py"
    folded = _cl(c, "paths")
    assert _puh(_ph(c)) == c  # exact inverse
    assert len(folded) < len(c)  # shrinks
    assert folded != c
    c = "src/app/main.rs\nsrc/app/lib.rs\nsrc/app/util.rs\ntests/a.rs\n"
    assert _cl(c, "paths") == "src/app/\nmain.rs\nlib.rs\nutil.rs\ntests/\na.rs\n"
    c = "app/[slug]/page.tsx\napp/[slug]/layout.tsx\n"
    assert _cl(c, "paths") == "app/[slug]/\npage.tsx\nlayout.tsx\n"


def test_path_fold_safe_passthrough_on_non_path_shapes():
    # grep path:line:content is the search fold's job, not paths -> unchanged
    assert _cl("a/b.py:12:def f\na/b.py:15:x", "paths") == "a/b.py:12:def f\na/b.py:15:x"
    # trailing-slash dir entries and single paths -> unchanged
    assert _cl("./a/b/\n./a/c/", "paths") == "./a/b/\n./a/c/"
    assert _cl("./only/one.py", "paths") == "./only/one.py"


# `find .` prints a top-level file as `./setup.py`: a row under its root alone.
_FIND_DOT = (
    "./README.md\n"
    "./headroom/cli/main.py\n"
    "./headroom/cli/wrap.py\n"
    "./headroom/cli/proxy.py\n"
    "./pyproject.toml\n"
    "./tests/test_cli/test_wrap.py\n"
    "./tests/test_cli/test_proxy.py\n"
)


def test_path_fold_takes_a_row_under_a_dot_root_alone_in_a_known_listing():
    folded = _cl(_FIND_DOT, "paths", listing=True)
    assert folded == (
        "./\nREADME.md\n./headroom/cli/\nmain.py\nwrap.py\nproxy.py\n"
        "./\npyproject.toml\n./tests/test_cli/\ntest_wrap.py\ntest_proxy.py\n"
    )
    assert _puh(folded) == _FIND_DOT
    assert _cl(_FIND_DOT, "paths") == _FIND_DOT


@pytest.mark.parametrize("root", ["./", "../", "." + chr(92), ".." + chr(92)])
def test_dot_root_rows_fold_only_when_known_to_be_a_listing(root):
    # As plain text these may be commands to run. Folded, `prepare` alone is a
    # different command: the one on PATH.
    rows = f"{root}prepare\n{root}compile\n{root}check\n"
    assert _cl(rows, "paths") == rows
    folded = _cl(rows, "paths", listing=True)
    assert folded == f"{root}\nprepare\ncompile\ncheck\n"
    assert _puh(folded, backslash=True) == rows


@pytest.mark.parametrize(
    "text",
    [
        "/vmlinuz\n/usr/lib/a.so\n/usr/lib/b.so\n",  # "/" alone is no root for a row
        "README.md\n./src/a.py\n./src/b.py\n",  # a bare name is not a row
        "./configure\nmake\n",
        "./\n./src/a.py\n./src/b.py\n",  # "./" alone has no basename
    ],
)
def test_path_fold_keeps_text_with_rows_that_are_still_not_paths(text):
    assert _cl(text, "paths") == text
    assert _cl(text, "paths", listing=True) == text


def test_path_fold_mixed_content_roundtrips_or_passes_through():
    # a non-path no-slash line among paths must never corrupt: compact_lossless
    # verifies and returns original if the fold isn't exactly reversible.
    c = "./a/b/f.py\n./a/b/g.py\nsome log line\n./a/b/h.py"
    out = _cl(c, "paths")
    assert _puh(_ph(out)) == out or out == c  # never corrupts
    # simplest invariant: decoding whatever we emit reconstructs the input
    assert _puh(_ph(c)) == c or _cl(c, "paths") == c


def test_path_fold_leaves_html_closing_tags_alone():
    # `</body>` is markup, not dir `</` + base `body>`. The fold round-trips,
    # but the model only sees the folded side and reads broken HTML.
    tail = "  </script>\n</body>\n</html>\n"
    assert _cl(tail, "paths") == tail
    assert _cl("</body>\n</html>", "paths") == "</body>\n</html>"


@pytest.mark.parametrize(
    "text",
    [
        "{{#each people}}\n{{#if active}}\n<p>{{name}}</p>\n{{/if}}\n{{/each}}\n",
        "{#each items as item}\n  <li>{item}</li>\n{/each}\n{/if}\n",
        "<pre>\n&lt;/body&gt;\n&lt;/html&gt;\n</pre>\n",
        "Results for 3 hosts:\nN/A\nN/A\nN/A\n",
        # sections made only of closers
        "{{/if}}\n{{/each}}\n",
        "{/if}\n{/each}\n",
        "[/quote]\n[/b]\n",
        "&lt;/body&gt;\n&lt;/html&gt;\n",
    ],
)
def test_path_fold_skips_text_that_only_contains_path_shaped_lines(text):
    # Closers and slashed values among other lines are not a path listing.
    assert _cl(text, "paths") == text


def test_router_keeps_html_closing_tags_in_mixed_content(monkeypatch):
    # A page tail (no DOCTYPE/<html> root, so no HTML override) with a JSON-LD
    # block routes MIXED; every section gets the lossless folds tried on it.
    monkeypatch.delenv("HEADROOM_LOSSLESS_COMPACTION", raising=False)
    ld = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "Product",
            "name": "Example Widget",
            "offers": {"@type": "Offer", "price": "19.00", "priceCurrency": "USD"},
        },
        indent=2,
    )
    body = "".join(
        f"    <p>Paragraph {i} of the example page with some ordinary text.</p>\n"
        for i in range(20)
    )
    tail = (
        "  <main>\n" + body + "  </main>\n"
        '  <script type="application/ld+json">\n' + ld + "\n  </script>\n</body>\n</html>\n"
    )
    result = ContentRouter(ContentRouterConfig()).compress(tail)
    # Fails loudly if routing changes, so the test cannot silently stop
    # covering the mixed path.
    assert result.strategy_used.value == "mixed"
    assert result.compressed.endswith("  </script>\n</body>\n</html>\n")
    assert "</\n" not in result.compressed


# ---- EXPERIMENT: HEADROOM_EXPERIMENTAL_READ_KEEP_RATIO (light Kompress on reads) ----
def test_experimental_read_keep_ratio_flag_and_gating(monkeypatch):
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    # OFF by default -> verbatim (helper returns None, no compression attempted)
    monkeypatch.delenv("HEADROOM_EXPERIMENTAL_READ_KEEP_RATIO", raising=False)
    r_off = ContentRouter(ContentRouterConfig())
    assert r_off._exp_read_keep_ratio == 0.0
    assert r_off._experimental_compress_read("x" * 500) is None

    # ON -> calls Kompress at the ratio; keeps result only if it actually shrank
    monkeypatch.setenv("HEADROOM_EXPERIMENTAL_READ_KEEP_RATIO", "0.9")
    r_on = ContentRouter(ContentRouterConfig())
    assert r_on._exp_read_keep_ratio == 0.9
    seen = {}

    def fake_ml(content, context, question=None, target_ratio=None):
        seen["ratio"] = target_ratio
        return content[: len(content) // 2], 10  # pretend it shrank

    monkeypatch.setattr(r_on, "_try_ml_compressor", fake_ml)
    out = r_on._experimental_compress_read("y" * 500, "ctx")
    assert out is not None and len(out) < 500  # adopted (shrank)
    assert seen["ratio"] == 0.9  # ratio threaded through

    # no-shrink -> None (fall back to verbatim protection)
    monkeypatch.setattr(
        r_on, "_try_ml_compressor", lambda c, ctx, question=None, target_ratio=None: (c, 1)
    )
    assert r_on._experimental_compress_read("z" * 500) is None
    # sub-floor content never attempted
    assert r_on._experimental_compress_read("short") is None


# --- directory-prefix fold: grep -rn across many distinct files ---
from headroom.transforms.lossless_compaction import (  # noqa: E402
    _ExpansionLimitExceeded,
    compact_lossless,
    search_dir_heading,
    search_dir_unheading,
)


def test_search_dir_fold_factors_directory_across_distinct_files() -> None:
    # Sorted grep -rn output: same-dir files are consecutive, one match each, so
    # the file-heading fold saves nothing but the shared directory repeats on
    # every row. The dir fold factors it out — byte-losslessly.
    grep = (
        "\n".join(f"headroom/proxy/mod_{i:02d}.py:{i + 1}:    x = compress(p)" for i in range(12))
        + "\n"
    )
    folded = compact_lossless(grep, "search")
    assert len(folded) < len(grep)  # actually shrank (0% before this fold)
    assert "headroom/proxy/" in folded  # directory factored to a header line
    assert search_dir_unheading(folded) == grep  # exact byte round-trip
    assert search_dir_unheading(search_dir_heading(grep)) == grep


def test_search_dir_fold_roundtrips_mixed_and_passthrough() -> None:
    mixed = (
        "src/a/x.py:1:hit one\nsrc/a/y.py:2:hit two\n"
        "== a plain banner ==\n"
        "src/b/z.py:3:content with a colon: value\nnoslash.py:4:pathless row\n"
    )
    out = compact_lossless(mixed, "search")
    assert search_dir_unheading(out) == mixed or search_unheading(out) == mixed or out == mixed


def test_search_file_fold_still_wins_for_many_matches_one_file() -> None:
    # Many matches in ONE file: the file fold is smaller, and compact_lossless
    # keeps whichever candidate round-trips and is smallest.
    grep = "\n".join(f"headroom/proxy/server.py:{i}:    line {i}" for i in range(1, 40)) + "\n"
    out = compact_lossless(grep, "search")
    assert len(out) < len(grep)
    assert search_unheading(out) == grep


# --- Windows separators: ripgrep and Claude Code's Grep print "\" in paths ---
_DEEP_ROWS = "".join(
    f"crates/headroom-core/src/{folder}/{name}.rs:{line}:use std::collections::HashMap;\n"
    for folder, names in (
        ("transforms", ("anchor", "content", "diff", "log", "search", "smart")),
        ("ccr", ("store", "marker", "resolve", "batch")),
        ("signals", ("keyword", "tokens", "budget", "error")),
    )
    for line, name in enumerate(names, start=3)
)


def _windows(rows: str) -> str:
    """The same grep rows as a Windows tool prints them: backslashes in each path."""
    out = []
    for row in rows.splitlines(keepends=True):
        path, rest = row.split(":", 1)
        out.append(path.replace("/", chr(92)) + ":" + rest)
    return "".join(out)


def test_search_dir_fold_handles_windows_backslash_paths() -> None:
    windows = _windows(_DEEP_ROWS)
    folded = compact_lossless(windows, "search")
    assert len(folded) == len(compact_lossless(_DEEP_ROWS, "search")) < len(windows)
    assert folded.split("\n")[0] == chr(92).join(
        ["crates", "headroom-core", "src", "transforms", ""]
    )
    assert search_dir_unheading(folded, backslash=True) == windows


def test_windows_rows_whose_content_ends_in_a_backslash_round_trip() -> None:
    # A shell line continuation in the matched text must not read as a header.
    posix = "".join(
        f"docs/guides/page_{i}.md:{i + 1}:headroom proxy --port 8787 {chr(92)}\n" for i in range(12)
    )
    windows = _windows(posix)
    folded = compact_lossless(windows, "search")
    assert len(folded) < len(windows)
    assert search_dir_unheading(folded, backslash=True) == windows


def test_slash_fold_keeps_a_line_ending_in_a_backslash_as_text() -> None:
    # Without backslash=True a "\" never ends a header, so a text line ending in
    # one stays text even when a grep row with no folder follows it.
    text = f"src/app/a.py:1:x\nsrc/app/b.py:2:y\nrun it with {chr(92)}\nREADME.md:3:z\n"
    assert search_dir_unheading(search_dir_heading(text)) == text


def test_mixed_separators_keep_the_slash_fold_when_it_is_smaller() -> None:
    # `rg pat headroom/cli headroom/proxy` on Windows prints headroom/cli\x.py.
    # With the two folders interleaved, factoring headroom/ beats a header per
    # folder, so the "/" fold must stay available alongside the backslash one.
    mixed = "".join(
        f"headroom/{folder}{chr(92)}mod_{i}.py:{i + 1}:import json\n"
        for i in range(12)
        for folder in ("cli", "proxy")
    )
    assert compact_lossless(mixed, "search") == search_dir_heading(mixed)


@pytest.mark.parametrize(
    ("name", "tool_input", "label"),
    [
        ("Grep", {"pattern": "HashMap", "path": "crates"}, "router:excluded:lossless_search"),
        ("bash", {"command": "rg -n HashMap crates"}, "router:bash:lossless_search"),
    ],
)
def test_windows_search_output_takes_the_lossless_dir_fold(name, tool_input, label, tokenizer):
    windows = _windows(_DEEP_ROWS)
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": name, "input": tool_input}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": windows}],
        },
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    out = result.messages[1]["content"][0]["content"]
    assert label in result.transforms_applied
    assert search_dir_unheading(out, backslash=True) == windows


# --- Windows separators in path listings: rg --files, rg -l, PowerShell ---
_DEEP_FILES = "".join(
    f"crates/headroom-core/src/{folder}/{name}.rs\n"
    for folder, names in (
        ("transforms", ("anchor", "content", "diff", "log", "search", "smart")),
        ("ccr", ("store", "marker", "resolve", "batch")),
        ("signals", ("keyword", "tokens", "budget", "error")),
    )
    for name in names
)


@pytest.mark.parametrize("root", ["", "./"])  # rg --files / PowerShell Resolve-Path -Relative
def test_path_fold_handles_windows_backslash_paths(root) -> None:
    posix = "".join(root + row for row in _DEEP_FILES.splitlines(keepends=True))
    windows = posix.replace("/", chr(92))
    folded = compact_lossless(windows, "paths", listing=True)
    assert len(folded) == len(compact_lossless(posix, "paths")) < len(windows)
    first_header = f"{root}crates/headroom-core/src/transforms/".replace("/", chr(92))
    assert folded.split("\n")[0] == first_header
    assert _puh(folded, backslash=True) == windows


def test_mixed_separator_listing_takes_the_smaller_fold() -> None:
    # `rg --files headroom/cli headroom/proxy` on Windows prints headroom/cli\x.py.
    grouped = "".join(
        f"headroom/{folder}{chr(92)}mod_{i}.py\n" for folder in ("cli", "proxy") for i in range(12)
    )
    assert compact_lossless(grouped, "paths", listing=True) == _ph(grouped, backslash=True)
    assert compact_lossless(grouped, "paths") == _ph(grouped)
    # Interleaved folders: factoring headroom/ beats a header per row, so the
    # "/" fold has to stay a candidate, and its bases may hold a "\".
    interleaved = "".join(
        f"headroom/{folder}{chr(92)}mod_{i}.py\n" for i in range(12) for folder in ("cli", "proxy")
    )
    assert compact_lossless(interleaved, "paths", listing=True) == _ph(interleaved)


_REGEX_LISTS = {
    "anchored": ["^invoice@A@d$", "^invoice@A@w$"],
    "star": ["^invoice@A@d*$", "^invoice@A@w*$"],
    "quantified": ["invoice@A@d{2}@A@tvalue", "invoice@A@d{2}@A@tstatus"],
    "bracket": ["invoice@A@d[0-9].pdf", "invoice@A@d[0-9].csv"],
    "tab-and-extension": ["foo@A@tday.txt", "foo@A@tnight.txt"],
    "escaped-dots": ["ads@A@.example@A@.com", "ads@A@.example@A@.net"],
    "looks-like-a-listing": ["src@A@services@A@service_1.py", "src@A@services@A@service_2.py"],
}


@pytest.mark.parametrize("rows", _REGEX_LISTS.values(), ids=_REGEX_LISTS)
def test_backslash_rows_stay_whole_unless_known_to_be_a_listing(rows) -> None:
    text = "".join(row.replace("@A@", chr(92)) + "\n" for row in rows)
    assert compact_lossless(text, "paths") == text


@pytest.mark.parametrize(
    "text",
    [
        # A lone leading "\" is not a path root.
        f"{chr(92)}home{chr(92)}a.py\n{chr(92)}home{chr(92)}b.py\n",
        # The "/" fold's markup rule holds with "\" as a separator too.
        f"{{{{/if}}}}{chr(92)}x.py\n{{{{/if}}}}{chr(92)}y.py\n",
        f"app{chr(92)}a.py\nnot a path\napp{chr(92)}b.py\n",
    ],
    ids=["lone-root", "template-closers", "not-pure"],
)
def test_backslash_path_fold_skips_rows_that_are_not_paths(text) -> None:
    assert _ph(text, backslash=True) == text


@pytest.mark.parametrize("sep", ["/", chr(92)], ids=["slash", "backslash"])
def test_paths_fold_does_not_decode_text_that_is_not_a_listing(sep) -> None:
    # A long line ending in a separator is not a header here. Decoding the text
    # anyway would copy it onto every following row: 5000 * 500 characters.
    text = "h" * 5000 + sep + "\n" + "".join(f"f{i}.py\n" for i in range(500))
    tracemalloc.start()
    try:
        assert compact_lossless(text, "paths", listing=True) == text
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20 * len(text)


@pytest.mark.parametrize("sep", ["/", chr(92)], ids=["slash", "backslash"])
@pytest.mark.parametrize("end", ["", "\n"], ids=["no-newline", "newline"])
def test_path_unheading_stops_at_its_limit(sep, end) -> None:
    # The blank line ends the listing, so "note" is passed through.
    text = "\n".join(["src" + sep, "a.py", "b.py", "c.py", "", "note"]) + end
    decoded = "\n".join([f"src{sep}{name}.py" for name in "abc"] + ["", "note"]) + end
    assert _puh(text, len(decoded), backslash=True) == decoded
    with pytest.raises(_ExpansionLimitExceeded):
        _puh(text, len(decoded) - 1, backslash=True)


def test_paths_fold_bounds_its_verification(monkeypatch) -> None:
    # A candidate smaller than the content that would decode to 2000 * 1000 characters.
    content = "x" * 8000
    bomb = "h" * 2000 + "/\n" + "f\n" * 1000
    monkeypatch.setattr(
        "headroom.transforms.lossless_compaction.path_heading", lambda text, **_: bomb
    )
    tracemalloc.start()
    try:
        assert compact_lossless(content, "paths") == content
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20 * len(content)


_LISTING_COMMANDS = [
    "find .",
    "find . -type f -name '*.py' -not -path './.git/*'",
    "find . \\( -name '*.py' -o -name '*.rs' \\) -print | sort | head -n 50",
    "find .. -maxdepth 2 -mtime -7 2>/dev/null",
    "cd repo && find src tests -newer setup.py",
    "bash -lc 'find . -type f'",
    "cd . && find . -name '*.py'",
    "cd . && find . -type f",
    "cd ${REPO} 2>/dev/null; find .",  # only a plain redirect in the "cd" prefix
    "cd a; cd b &&\nfind .",  # a line break after "&&" continues the command
    "find . -name 'a&b'",  # a quoted "&" ends no command
    "find . -name '*.py' 2>&1 | sort",  # nor does one in a redirect
    "find . -type f 2>&1",
    "find . -type f 2>&1|sort 2>/dev/null",
    "find . -type f </dev/null",
    "find . -regex '.*\\.py$'",  # a quoted "$" or brace list expands to nothing
    "find . -name '{-exec,cat}'",
    'cd "$(git rev-parse --show-toplevel)" && rg --files',
    "cd repo \\\n  && rg --files",  # a line continued before "&&"
    "rg --files",
    "rg --files src tests",
    "rg -l HashMap crates",
    "rg -il 'import re' headroom",
    "rg -g '*.py' -l x",
    "rg -tpy -l x",
    "rg -e pat -l src",
    "rg --files-with-matches x",
    "rg --files-without-match x",
    "rg.exe --files",
    "/bin/rg --files",
    "rg --regexp pat -l src",
    "rg --glob=*.py -l x",
    "rg 'a # b' -l src",  # a quoted # starts no comment
    "rg C# -l src",  # nor does one inside a word
    "rg --files  # every file",
    "rg --files .\\",  # PowerShell: the trailing backslash is part of the path
    "rg --files .\\headroom\\ | sort",
    "rg --files 'C:\\src\\'",  # single quotes: "\" is a character in both shells
    "grep -rl 'foo\\|bar' .",
    'grep -rl "foo\\|bar" .',
    "rg --files |\n  sort",  # a line break after "|" continues the pipeline in both shells
    "rg --files |\n\n  sort | head -20",
    "bash -c 'rg --files |\n sort'",
    "Get-ChildItem -Recurse -Name |\n  Sort-Object",
    "grep -rl foo .",
    "grep -rL foo .",
    "grep -r --files-with-matches foo .",
    "fd",
    "fd -e py",
    "fd '\\.py$' 2>$null",
    "fd .py$",
    'fd "\\.(py|rs)$"',
    'rg "a$|b$" -l src',
    'rg -l "[$]" .',
    "rg -l [$] .",
    "bash -lc \"rg -l 'foo$' .\"",
    "rg -l foo -g *.{ts,tsx}",  # brace lists and globs that can't make an option
    "find . -name *.py -o -path src/*",
    "grep -rl foo --include=*.py *",
    "LC_ALL=C timeout 30 /usr/bin/find . -type f",
    "/bin/timeout 5 find . -type f",
    "find . -type f |\n\tsort",
    "find . -type f | sort '-k1.2'",
    "grep --color=never --exclude-dir x -l foo .",
    "find src/{a,b} -name '*.py'",
    "Get-ChildItem -Recurse -Name -Exclude @('a', \"b\")",
    "gci -Recurse -Name -Include '*.py', '*.rs' | select -First 50",
    "find . \\( ! -name '*.py' -o \\( -name a \\) \\)",
    'cd "$HOME/repo" && rg --files',
    "fdfind -H rs crates",
    "cd repo && rg --files",
    "sudo rg --files",
    "rg --files 2>/dev/null",
    "rg --files | sort",
    "rg -l 'a|b' src | sort | uniq | head -n 40",
    "rg --files | tail -20",
    "rg --files | sort -k 2 -n | tail -n 5",  # a number as the value of a count option
    "rg --files | uniq -f 1",
    "rg --files | head --lines 120",  # its long form
    "rg --files | head -qn 120",  # a short group ending in it
    "rg --files | tail --bytes 4096 | sort --key 2 | uniq --skip-fields 1",
    "rg --files | sort -t , -k 2 -rV | uniq -i",  # an option value need not be a number
    "rg --files | tail -n +2 | head -n -5",
    "rg --files | head --lin 20",  # a unique prefix of a long option, as GNU allows
    "rg --files | sort -t ' ' -k 2",  # a quoted separator is one argument
    "rg --files | sort -t '|' -k 1 | uniq",  # and a quoted "|" is no pipe
    "Get-ChildItem -Recurse -Name | Sort-Object -Top 10",
    "Get-ChildItem -Recurse -Name | sort -u",  # Sort-Object -Unique and GNU sort -u alike
    "Get-ChildItem -Recurse -Name | select -First 10",  # and select is Select-Object
    "pwsh -c 'rg --files | Sort-Object -Descending'",
    "rg --files | sort | Select-Object -First 5",
    "fd -e py | select -First 5 | Sort-Object -Desc",
    "Get-ChildItem -Recurse -Name | Select-Object -First:50",  # a value after a colon
    "Get-ChildItem -Recurse -Name | Select-Object -First: 50 -Skip:2",
    "Get-ChildItem -Recurse -Name | Sort-Object -Descending:$false",
    "Get-ChildItem -Recurse -Name | Sort-Object -Desc | select -F 5",  # a unique prefix
    "Get-ChildItem -Recurse -Name | Select-Object -Skip 2",  # an exact name, not a prefix
    'bash -lc "rg --files | head -20"',
    "bash -c 'rg --files' | sort",
    "pwsh -Command 'rg --files'",
    "pwsh -NoProfile -ExecutionPolicy Bypass -c 'rg --files'",
    "pwsh -c 'rg --files .\\R`&D'",  # PowerShell's escape: "&" is a character
    "powershell.exe -c 'Get-ChildItem -Recurse -Name'",
    "Get-ChildItem -Recurse -File -Name headroom",
    "gci -r -name",
    "Get-ChildItem -Recurse -File headroom | Resolve-Path -Relative",
    "Get-ChildItem -Recurse -Name | Sort-Object | Select-Object -First 50",
    "Resolve-Path -Relative .\\headroom\\proxy\\*.py",
    "Resolve-Path -Relative .\\src\\*.rs | Sort-Object",
]
_OTHER_COMMANDS = [
    "",
    "cat rules.txt",
    "type rules.txt",
    "rg -n foo src",
    "rg -INtlua foo",  # -t takes "lua": the l is not -l
    "rg -e -l src",  # -e takes "-l": the pattern
    "rg --no-filename --regexp -legacy rules.txt",  # so does --regexp
    "rg --replace -l foo rules.txt",
    "rg --context-separator -l -C1 foo rules.txt",
    "grep --regexp -l rules.txt",
    "grep --label -l foo",
    "rg --no-filename legacy rules.txt # -l",  # a comment is not an argument
    "rg -n foo src  # --files",
    "rg 'a -l b' rules.txt",  # a quoted pattern is one argument
    "rg -l 'unclosed",
    "rg -A l foo",
    "rg -- --files rules.txt",
    "rg -L foo src",  # follow symlinks, not a listing
    "rg --no-filename foo rules",
    "grep -h foo rules.txt",
    "grep -e -l rules.txt",
    "grep -f l rules.txt",
    # find's actions that run a command or print something else than the path.
    "find . -name steps.sh -exec cat {} +",
    "find . -name steps.sh -execdir cat {} ';'",
    "find . -name steps.sh -ok cat {} ';'",
    "find . -name steps.sh -okdir cat {} ';'",
    "find . -exec cat steps.sh ';'",
    "find . -execdir cat steps.sh ';'",
    "find . -ok cat steps.sh ';'",
    "find . -okdir cat steps.sh ';'",
    "find . '-exec' cat steps.sh ';'",
    "find . -ex\\ec cat steps.sh ';'",
    # Bash ends a word at a redirect, so these run cat or take "--files" as a pattern.
    "find . -name steps.sh -exec>&1 cat {} +",
    "find . -name steps.sh -exec >&1 cat {} +",
    "find . -exec>&1 cat steps.sh ';'",
    "find . -exec >&1 cat steps.sh ';'",
    "find . -exec 2>/dev/null cat steps.sh ';'",
    "find . -exec>/dev/stderr cat steps.sh ';'",
    "find . -name steps.sh -exec>/dev/stderr cat '{}' +",
    "timeout 2> find 5 cat steps.sh",  # the file is named find
    "find . -name steps.sh 2>&--exec cat '{}' +",  # `2>&-`, then `-exec`
    "find . -print0>&1",  # the 0 is the option's
    "rg --no-filename foo 2>/dev/null--files",  # and this is one file name
    "rg -e>&1 --files steps.sh",
    "rg -e 2>/dev/null --files steps.sh",
    "rg --files | sort>&1 steps.sh",
    'find . | sort "2">&1',  # reads the file 2
    "find . | sort ''2>&1",
    "rg --files | sort < steps.sh",
    "find . &>/dev/stdout cat steps.sh",  # dash: "&", then a redirect of cat
    # Bash's other ways to make an option, or a quote, out of something else.
    "find . {-exec,cat} steps.sh ';'",
    "find . -ex{ec,} cat steps.sh ';'",
    "rg --files (Write-Host x)",
    "rg --files @(e:'cat steps.sh':)",
    "find . $'-exec' cat steps.sh ';'",
    "find . $\"-exec\" cat steps.sh ';'",
    "find . -ex$@ec cat steps.sh ';'",  # "$@" is empty
    "find . -exec$false cat steps.sh ';'",  # and so is "$false" in Bash
    'fd $"-x" cat steps.sh',
    "rg -e$EMPTY --files steps.sh",
    'rg -e "$EMPTY" --files steps.sh',
    "rg --files $'\\'' & cat steps.sh #'",
    'find . "$ACTION" steps.sh',
    "grep -h -m $[100 -LINENO] '^\\./' steps.sh",  # Bash's arithmetic
    'grep -h -m "$[100]" -l steps.sh',
    # xargs and `env -S` add arguments, a variable can change the program or how it reads
    # its options, and a program in the project may be a script.
    "xargs --arg-file=actions.txt find .",
    "/usr/bin/xargs -a actions.txt find .",
    "env -Scat find steps.sh",
    "env --split-string=cat find steps.sh",
    "env --s=cat find steps.sh",
    "PATH=. find .",
    "POSIXLY_CORRECT=1 grep -h step -l steps.sh",
    "./find .",
    "tools/rg --files",
    "/home/me/repo/find .",
    "/usr/bin/../../home/me/repo/find .",
    "timeout 5 /home/me/repo/find .",
    "/home/me/repo/bash -c 'find .'",
    "bash -c '/home/me/repo/find .'",
    ".\\rg.exe --files tests",
    "C:\\repo\\rg.exe -l x",
    "python3 -m find",
    "uv run find .",
    ".\\find .",
    # grep takes a shortened option name, so "-l" is the pattern.
    "grep --reg -l steps.sh",
    "grep --regexp -l steps.sh",
    "grep --lab -l step steps.sh",
    "rg --hostname-bin -l step steps.sh",
    # A glob may match a file named like an option, or add files to read.
    "find . -ex* cat steps.sh ';'",
    "find . -exe[c] cat steps.sh ';'",
    "find *",
    "find . [-.]exec cat steps.sh ';'",
    "find . *{c,x} cat steps.sh ';'",
    "fd *.sh",
    "grep -h * -l steps.sh",
    "grep -m * -l steps.sh",
    "rg -* -l steps.sh",
    "rg --files | sort -t *",
    "rg --files | head -n 5 *",
    "fd --format ./step-{}",
    "find . -fls\\",  # zsh drops the last "\"
    "find . \\' \\\n'-exec' cat steps.sh '{}' +",  # Bash joins the lines
    "find . \\' -ex\\\nec' cat steps.sh '{}' +",
    # PowerShell makes other words out of these.
    "find . @('-name', 'steps.sh', '-exec', 'cat', '{}', '+')",
    "rg --files | head -n @('5', 'steps.sh')",
    "Get-ChildItem -Name -Exclude @(./show.sh)",
    "find 'a -exec cat steps.sh ; ',b",
    "find b,'a -exec cat steps.sh ; '",
    "rg 'x'-e -l steps.sh",
    "find .'-exec' cat steps.sh ';'",
    "find . -name.'-exec' cat steps.sh ';'",
    "find . ]-exec cat steps.sh ';'",
    "rg -e @x --files steps.sh",
    "rg -e --% --files steps.sh",
    "grep -h.l steps.sh",
    "rg --files | head -n5./steps.sh",
    "rg --files | sort -k1./steps.sh",
    "rg -e x ,\t--files steps.sh",
    "rg -e x\t,--files steps.sh",
    "find ./* cat steps.sh ';'",  # expands to "-exec", without the "./"
    "grep -h ./* -l steps.sh",
    "find . \\( ./show.sh \\)",
    "find . \u201c-exec\u201d cat steps.sh ';'",
    "rg x\u00a0-e -l steps.sh",
    "rg --files\rcat steps.sh",
    # Bash reads "\'" as a character, PowerShell as a path and a quote.
    "find . \\' $ACTION \\'",
    "find . \\' ' $ACTION ' \\'",
    "find . \\' ' -exec>/dev/stderr cat \"{}\" + ' \\'",
    "rg --files \\' $(./show.sh) \\'",
    "rg --files \\' '$(./show.sh)' \\'",
    "find . -type f -ls",
    "find . -type f -printf '%f\\n'",
    "find . -type f -print0",
    "find . -type f $ACTION",  # what it expands to is not known
    "rg --files *(e:'cat steps.sh':)",  # zsh runs the code of such a pattern
    "find . $(cat action.txt)",
    "find . `cat action.txt`",
    'rg --files "$(cat steps.sh >&2)"',  # a substitution's errors are printed too
    'rg --files "`cat steps.sh >&2`"',
    'cd "$(cat steps.sh)"; find .',
    # The quoted path of the cd holds the "&& find", and show.sh runs after it.
    "cd 'a && find . #' ; ./show.sh",
    "cd $'\\' && find . #' ; ./show.sh",
    "cd .\\' && find . #' ; ./show.sh",  # in PowerShell
    "cd \\' $(./show.sh) \\' ; find .",  # in Bash
    "cd \\' '$(./show.sh)' \\' ; find .",  # in PowerShell
    'find "prepare" < steps.sh',  # Windows' find prints the matching lines
    "find . -type f | xargs cat",
    "find . -type f; cat steps.sh",
    # The line break ends the cd, so cat runs too.
    "cd .\ncat steps.sh && find . -name '*.py'",
    "cd\ncat steps.sh && find . -name '*.py'",
    "cd . && cd sub\ncat steps.sh; find . -name '*.py'",
    "cd . > >(cat steps.sh) && find . -name absent",  # Bash runs what is in ">(...)"
    "cd . && cd . 2> >(cat steps.sh); find . -name absent",
    "cd <(cat steps.sh >&2); find . -name absent",
    "cd (./show.sh) ; find . -name absent",  # PowerShell runs it
    # A single "&" ends the command and runs it in the background.
    "find . -name '*.py' 2>&1 & cat steps.sh",
    "find . -type f > inventory.txt & cat steps.sh",
    "find . -type f&cat steps.sh",
    "rg --files & cat steps.sh",
    "bash -c 'find . -type f & cat steps.sh'",
    # So does one after PowerShell's escaped "`", or whose "`" the outer shell takes.
    "pwsh -c 'rg --files . ``& cat steps.sh'",
    'pwsh -c "rg --files . `& cat steps.sh"',
    "pwsh -c 'rg --files a`\" & cat steps.sh #\"'",
    "cd .\\\ncat steps.sh && find .",  # PowerShell: the "\" is part of the path
    "fd -x cat",
    "fd '-x' cat",
    "fd -\\x cat",
    "fd $ACTION",
    "fd --exec-batch cat",
    "fd -HX cat",
    "rg --files | xargs cat",
    "rg --files | head -n 120 123",  # head prints the file named 123
    "rg --files | head --lines 120 123",
    "rg --files | head -qn 120 123",
    "rg --files | head -nq 120",  # -n takes "q": 120 is a file
    "rg --files | head -- 5",
    "rg --files | sort --check 5",  # a long option is no group: --check takes no value
    # Options that make a row filter read a file, or print something else.
    "rg --files | sort --files0-from=manifest",
    "rg --files | sort --files0-from manifest",
    "rg --files | sort -o out.txt",
    "rg --files | sort --debug",
    "rg --files | uniq -c",
    "Get-ChildItem -Name | Select-Object -ExpandProperty Length",
    "Get-ChildItem -Name | Select-Object -First",  # no count given
    "Get-ChildItem -Name | select Length",  # -Property: a table
    "Get-ChildItem -Name | select Unique",  # of the property Unique: not -Unique
    "Get-ChildItem -Name | Select-Object -Property:Length",
    "Get-ChildItem -Name | Select-Object -Exp Length",  # -ExpandProperty, by a prefix
    "Get-ChildItem -Name | Select-Object -S 1",  # -Skip, -SkipLast or -SkipIndex
    "rg --files | sort -Top 5",  # GNU sort outside PowerShell: -T op, and 5 is a file
    "bash -c 'rg --files | sort -Top 5'",
    # PowerShell aliases sort to Sort-Object only on Windows; elsewhere it runs GNU sort.
    "pwsh -c 'rg --files | sort -Top rules.txt'",  # GNU: -T op, and rules.txt is a file
    "Get-ChildItem -Recurse -Name | sort -Descending",
    "rg --files | head -n '5",  # a quote left open
    "rg --files | sort -t \\' rules.txt -t\\'",  # Bash: \' is a quote mark, rules.txt a file
    "rg foo\\ -l rules.txt",  # Bash: the pattern is "foo -l"
    "rg foo\\ -l .\\",  # and so it is when the command ends in "\"
    "rg \\-l foo rules.txt",  # PowerShell: the pattern is \-l
    "rg --files | head \\-n 5",  # PowerShell: \-n and 5 are files
    "rg --files | head 7",
    "rg --files | sort -n 5",  # sort's -n takes no value: 5 is a file
    "rg --files | uniq -c 3",
    "Get-ChildItem -Name | Select-Object -First 5 6",
    "rg --files | xargs -n1 head -5",
    "rg --files | head rules.txt",
    "rg --files | sed 's/a/b/'",
    "rg --files | wc -l",
    "rg --files | cut -c1-20",
    "bash -c 'rg --files' | xargs cat",
    "rg --files | grep -o x",
    "rg --files; cat rules.txt",
    "rg --files && cat rules.txt",
    "rg --files || cat rules.txt",
    "cat rules.txt | sort",
    "cat files.txt | xargs rg -l x",
    'bash -lc "cat rules.txt"',
    "bash list_files.sh",
    "bash show.sh -c 'rg --files'",  # the arguments of show.sh
    "bash -c 'grep -h step steps.sh' 'x -l'",  # the script is one word
    "bash -c grep -l steps.sh",
    'bash -c "find . \\"-exec\\" cat steps.sh"',
    "Get-ChildItem -Recurse",
    "Get-ChildItem | Resolve-Path",
    "Get-Content rules.txt | Resolve-Path -Relative",
    "Resolve-Path .\\src\\*.rs",  # absolute paths in a table
    "Resolve-Path -Relative x | Get-Content",
    "git show HEAD:rules.txt",
    "rg --files\ncat rules.txt",
    # Bash reads "\" as an escape, PowerShell as a character; where that moves a
    # pipe or line break the shell decides, and it is not known.
    "rg --no-filename --regexp \\\n  -legacy rules.txt",  # Bash: -legacy is the pattern
    "rg \\\n  --files crates",  # PowerShell: two commands
    "rg --files .\\\nGet-Content rules.txt",
    'rg --files ".\\crates\\" | ForEach-Object { Get-Content -LiteralPath $_ }',
    "rg --files .\\| xargs cat",
    "rg --files .\\; Get-Content rules.txt",
    "rg --files .\\&& Get-Content rules.txt",
    # The same inside bash -c: the script keeps its line breaks.
    "bash -c 'rg --no-filename --regexp \\\n  -legacy rules.txt'",
    "bash -c 'rg --files\ncat rules.txt'",
    'pwsh -Command "rg --files\nGet-Content rules.txt"',
    "rg --files |\n  xargs cat",  # the pipeline goes on, into a stage that reads files
    "rg --files |\n  sort\ncat rules.txt",
    "rg --files | # names\n  sort",
]


@pytest.mark.parametrize("command", _LISTING_COMMANDS)
def test_detects_commands_that_list_files(command) -> None:
    assert _bash_command_lists_files(command)


@pytest.mark.parametrize("command", _OTHER_COMMANDS)
def test_ignores_commands_that_do_not_list_files(command) -> None:
    assert not _bash_command_lists_files(command)


@pytest.mark.parametrize("send", [_openai, _anthropic], ids=["openai", "anthropic"])
@pytest.mark.parametrize(
    "command",
    [
        "rg --files crates",
        "rg -l HashMap crates",
        "fd -e rs | sort",
        "rg.exe --files crates",
        "Resolve-Path -Relative .\\crates\\*\\src\\*\\*.rs",
        "rg --files .\\crates\\",
        "bash -c 'rg --files crates |\n sort'",
        "rg --files crates | head --lines 120",
        "rg --files crates | sort -t ' ' -k 2",
        "Get-ChildItem -Recurse -Name crates | Sort-Object -Descending",
        "Get-ChildItem -Recurse -Name crates | Select-Object -First:120",
    ],
)
def test_windows_listing_takes_the_lossless_paths_fold(command, send, tokenizer) -> None:
    posix = "".join(
        f"crates/headroom-core/src/{folder}/module_{i:02}.rs\n"
        for folder in ("transforms", "ccr", "signals")
        for i in range(20)
    )
    windows = posix.replace("/", chr(92))
    out, transforms = send(command, windows, tokenizer)
    assert "router:bash:lossless_paths" in transforms
    assert out == _ph(windows, backslash=True)
    assert _puh(out, backslash=True) == windows


@pytest.mark.parametrize("send", [_openai, _anthropic], ids=["openai", "anthropic"])
@pytest.mark.parametrize(
    "command",
    [
        "cat rules.txt",
        "rg --no-filename foo rules",
        "rg --files | xargs cat",
        "rg --files |\n  xargs cat",
        "rg --files | head -n 120 123",
        "rg --files | sort --files0-from=manifest",
        "rg --files | sort -Top 5",
        "pwsh -c 'rg --files | sort -Top rules'",
        "rg --files | sort -t \\' rules -t\\'",
        "rg foo\\ -l rules",
        "rg --no-filename --regexp -legacy rules",
        "rg --no-filename foo rules # -l",
        "rg --no-filename --regexp \\\n  -legacy rules",
        'rg --files ".\\rules\\" | ForEach-Object { Get-Content -LiteralPath $_ }',
        "bash -c 'rg --no-filename --regexp \\\n  -legacy rules'",
        "bash -c 'rg --files\ncat rules.txt'",
    ],
)
def test_router_keeps_regex_rules_whole(command, send, tokenizer) -> None:
    # Every rule is also a valid Windows path; only the command tells them apart.
    rules = "".join(f"foo{chr(92)}tday_{i:03}.txt\n" for i in range(120))
    out, transforms = send(command, rules, tokenizer)
    assert "router:bash:lossless_paths" not in transforms
    assert "router:tool_result:lossless_paths" not in transforms
    assert out == rules


def test_windows_listing_that_does_not_fold_takes_the_general_path(tokenizer) -> None:
    # One folder per file: a header per row would only add bytes.
    listing = "".join(f"crate_{i:03}{chr(92)}lib.rs\n" for i in range(120))
    out, transforms = _anthropic("rg --files", listing, tokenizer)
    assert "router:bash:lossless_paths" not in transforms


@pytest.mark.parametrize("send", [_openai, _anthropic], ids=["openai", "anthropic"])
def test_posix_listing_takes_the_lossless_paths_fold(send, tokenizer) -> None:
    posix = "".join(f"crates/core/src/module_{i:03}.rs\n" for i in range(120))
    out, transforms = send("rg --files crates", posix, tokenizer)
    assert "router:bash:lossless_paths" in transforms
    assert _puh(out) == posix


@pytest.mark.parametrize("send", [_openai, _anthropic], ids=["openai", "anthropic"])
@pytest.mark.parametrize("root", ["./", "../"])
def test_router_folds_dot_root_rows_only_for_a_listing_command(root, send, tokenizer) -> None:
    # The same rows, once as a file's text and once as a listing's output.
    rows = "".join(f"{root}step-{i:03}.sh\n" for i in range(200))
    for command in (
        "cat steps.sh",
        "find . -name steps.sh -exec cat {} +",
        "find . -name steps.sh -exec>&1 cat {} +",
        "find . -name steps.sh -exec >&1 cat {} +",
        "find . @('-name', 'steps.sh', '-exec', 'cat', '{}', '+')",
        "find . -ex* cat steps.sh ';'",
        "xargs --arg-file=actions.txt find .",
        "grep --reg -l steps.sh",
        "grep --regexp -l steps.sh",
        "grep -h -m $[100 -LINENO] '^\\./' steps.sh",
        "rg --files | sort -t *",
        "cd .\ncat steps.sh && find . -name '*.py'",
        "cd . > >(cat steps.sh) && find . -name absent",
        "./find .",
        "/home/me/repo/find .",
        "python3 -m find",
        "find . -name '*.py' 2>&1 & cat steps.sh",
    ):
        out, transforms = send(command, rows, tokenizer)
        assert out == rows
        assert not any("lossless_paths" in t for t in transforms)
    for command in (
        f"find {root} -type f",
        f"find {root} -name '*.sh'",
        f"rg --files {root}",
        f"cd . && find {root} -type f",
        f"/usr/bin/find {root} -type f",
        f"cd . && find {root} -name '*.sh' 2>&1",
        f"find {root} -not -name 'a&b'",
    ):
        out, transforms = send(command, rows, tokenizer)
        assert "router:bash:lossless_paths" in transforms
        assert out == root + "\n" + rows.replace(root, "")
        assert _puh(out) == rows


def test_router_folds_a_find_listing_with_top_level_files(tokenizer) -> None:
    listing = "".join(f"./src/app/mod_{i}.py\n" for i in range(60))
    listing += "./setup.py\n" + "".join(f"./tests/unit/test_{i}.py\n" for i in range(60))
    out, transforms = _anthropic("find . -name '*.py'", listing, tokenizer)
    assert "router:bash:lossless_paths" in transforms
    assert len(out) < len(listing)
    assert _puh(out) == listing
