"""The router runs the Rust lossless pass on tool output of any size, and
terminal cleanup only on the output of a known non-read shell command."""

from __future__ import annotations

import pytest

from headroom.providers import OpenAIProvider
from headroom.tokenizer import Tokenizer
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

# A short coloured build: far below every lossy size floor, and no error text
# (error output is protected separately).
COLOURED = (
    "\x1b[1m\x1b[32m   Compiling\x1b[0m tokenizer_lite v0.3.0\n"
    "\x1b[1m\x1b[32m   Compiling\x1b[0m wordpiece v0.1.4\n"
    "\x1b[1m\x1b[32m    Finished\x1b[0m dev profile in 0.41s\n"
)
VISIBLE = (
    "   Compiling tokenizer_lite v0.3.0\n"
    "   Compiling wordpiece v0.1.4\n"
    "    Finished dev profile in 0.41s\n"
)
# A coloured log that repeats: above the small-result floor, and the exact run
# fold alone reaches the target ratio.
COLOURED_LOG = "\x1b[33mWARN\x1b[0m retrying connection to the package index\n" * 200


@pytest.fixture
def tokenizer():
    provider = OpenAIProvider()
    return Tokenizer(provider.get_token_counter("gpt-4o"), "gpt-4o")


def _apply(
    content: str,
    tokenizer,
    command: str = "pytest",
    config: ContentRouterConfig | None = None,
    **result: object,
) -> tuple[str, list[str]]:
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": command}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content, **result}],
        },
    ]
    result = ContentRouter(config or ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    return result.messages[1]["content"][0]["content"], result.transforms_applied


@pytest.mark.parametrize("command", ["cargo build", "cd /repo && pytest -q"])
def test_small_build_output_gets_terminal_cleanup(tokenizer, command: str) -> None:
    out, transforms = _apply(COLOURED, tokenizer, command=command)
    assert out == VISIBLE
    assert "router:shell_small_result:terminal_cleanup" in transforms, transforms
    assert not any("lossless_terminal" in t for t in transforms), transforms
    assert "<<ccr:" not in out


@pytest.mark.parametrize(
    "command",
    [
        "cat build.log",
        "cd /repo && sed -n '1,40p' build.log",
        "tail -n 20 build.log",
        "git show HEAD:build.log",
        "git diff build.log",
        "grep -n Compiling build.log",
    ],
)
def test_a_file_read_keeps_its_colour_codes(tokenizer, command: str) -> None:
    # The escape bytes belong to the file: small and large results reach the
    # provider byte for byte (the large one may be folded, exactly).
    from headroom.transforms.lossless_compaction import expand_runs

    out, transforms = _apply(COLOURED, tokenizer, command=command)
    assert out == COLOURED, transforms
    out, transforms = _apply(COLOURED_LOG, tokenizer, command=command)
    assert expand_runs(out, len(COLOURED_LOG)) == COLOURED_LOG, transforms
    assert not any("terminal_cleanup" in t for t in transforms), transforms


@pytest.mark.parametrize(
    "command",
    [
        "xxd f.bin",
        "od -c f",
        "jq -C . f.json",
        "awk 1 a.py",
        "python script.py",
        "ls --color=always",
        "svn diff",
        "cat a.py | tee /tmp/x",
        "find . | xargs cat",
        "make && git diff",
        "git --no-pager diff",
        "git -C r show",
        "git -c color.ui=always log -p",
        "cargo build | grep x a.py",
        "cargo run",
    ],
)
def test_commands_off_the_shared_allowlist_keep_their_colour(tokenizer, command: str) -> None:
    out, transforms = _apply(COLOURED, tokenizer, command=command)
    assert out == COLOURED, transforms


def test_shared_command_fixture_matches_the_rust_rule() -> None:
    # The same cases the Rust live zone checks: one allowlist, in Rust.
    import json
    from pathlib import Path

    from headroom.transforms.lossless_compaction import command_allows_cleanup

    fixture = (
        Path(__file__).resolve().parents[1]
        / "crates/headroom-core/tests/fixtures/terminal_cleanup_commands.json"
    )
    cases = json.loads(fixture.read_text())
    wrong = [c["command"] for c in cases if command_allows_cleanup(c["command"]) != c["allow"]]
    assert wrong == []


def test_large_coloured_log_fold_is_exact(tokenizer) -> None:
    # Above the small-result floor no step strips colour: the log fold is an
    # exact run collapse.
    from headroom.transforms.lossless_compaction import expand_runs

    out, transforms = _apply(COLOURED_LOG, tokenizer, command="cargo build")
    assert "\x1b[33mWARN\x1b[0m" in out
    assert expand_runs(out, len(COLOURED_LOG)) == COLOURED_LOG, transforms


def test_kill_switch_leaves_it_alone(tokenizer, monkeypatch):
    monkeypatch.setenv("HEADROOM_LOSSLESS_COMPACTION", "0")
    out, _ = _apply(COLOURED, tokenizer)
    assert out == COLOURED


def test_byte_exact_mode_runs_no_terminal_cleanup(tokenizer) -> None:
    out, transforms = _apply(
        COLOURED, tokenizer, command="cargo build", config=ContentRouterConfig(lossless=True)
    )
    assert out == COLOURED
    assert not any("terminal_cleanup" in t for t in transforms), transforms


LONE_SURROGATE = "\ud800"


def test_rust_steps_pass_lone_surrogates_through() -> None:
    # Escaped lone surrogates survive `json.loads`, but a Rust `&str` cannot
    # hold them, so the binding would raise instead of declining.
    from headroom.transforms import lossless_compaction as lc

    text = f"Compiling a{LONE_SURROGATE}\n" * 6
    assert lc.rust_lossless_pass(text, "build") == (text, None)
    assert lc.terminal_cleanup(COLOURED + LONE_SURROGATE) is None
    assert lc.command_allows_cleanup(f"cargo build --bin a{LONE_SURROGATE}") is False
    for step in (lc.collapse_runs, lc.expand_runs, lc.search_dir_heading, lc.search_dir_unheading):
        assert step(text) == text, step.__name__


def test_run_decoder_keeps_its_limit_on_text_rust_cannot_read() -> None:
    from headroom.exceptions import CompressionError
    from headroom.transforms import lossless_compaction as lc

    text = f"Compiling a{LONE_SURROGATE}\n" * 6
    assert lc.expand_runs(text, len(text)) == text
    with pytest.raises(CompressionError):
        lc.expand_runs(text, len(text) - 1)


@pytest.mark.parametrize("lossless", [False, True], ids=["default", "byte-exact"])
def test_lone_surrogates_reach_the_provider_unchanged(tokenizer, lossless: bool) -> None:
    content = COLOURED + LONE_SURROGATE + "\n"
    out, _ = _apply(
        content,
        tokenizer,
        command=f"cargo build --bin a{LONE_SURROGATE}",
        config=ContentRouterConfig(lossless=lossless),
    )
    assert out == content


def test_openai_tool_message_small_result_is_folded(tokenizer) -> None:
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "cargo build"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": COLOURED},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == VISIBLE


def test_short_search_hit_keeps_a_literal_carriage_return(tokenizer) -> None:
    # The \r is file data quoted by grep, not a terminal redraw.
    hit = "build.log:1:build failed\rretrying fetch from registry and waiting\n"
    out, _ = _apply(hit, tokenizer, command="grep -Hn --label=build.log 'build failed'")
    assert out == hit


# Short failing output that a fold would shrink (colour, strong error text).
FAILURE = (
    "\x1b[31mERROR\x1b[0m: build failed\n"
    "Traceback (most recent call last):\n"
    '  File "x.py", line 1, in <module>\n'
    "RuntimeError: boom\n"
)


def _apply_openai(content: str, tokenizer) -> str:
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "pytest"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": content},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    return result.messages[2]["content"]


def test_short_error_output_stays_verbatim_in_both_tool_result_shapes(tokenizer) -> None:
    assert _apply(FAILURE, tokenizer)[0] == FAILURE
    assert _apply_openai(FAILURE, tokenizer) == FAILURE


def test_is_error_flag_keeps_a_short_result_verbatim(tokenizer) -> None:
    failed = "\x1b[1m\x1b[31mcommand not found: tokenizer_lite\x1b[0m\n"
    assert _apply(failed, tokenizer)[0] != failed  # foldable without the flag
    assert _apply(failed, tokenizer, is_error=True)[0] == failed


def test_short_fold_keeps_a_nested_cache_breakpoint(tokenizer) -> None:
    # The newest tool_result is released for compression; its sub-block's
    # cache_control must ride on the rewritten block.
    messages = [
        {"role": "user", "content": "build it"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "bash",
                    "input": {"command": "cargo build"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [
                        {"type": "text", "text": COLOURED, "cache_control": {"type": "ephemeral"}}
                    ],
                }
            ],
        },
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True, prefix_replay_guaranteed=True
    )
    assert result.messages[2]["content"][0]["content"] == [
        {"type": "text", "text": VISIBLE, "cache_control": {"type": "ephemeral"}}
    ]


def test_legacy_function_read_is_not_folded_under_read_protection(tokenizer, monkeypatch) -> None:
    # A legacy role:function result has no call id to tie it to its command,
    # so with read protection on it may be a file read and stays byte-exact.
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    messages = [
        {"role": "user", "content": "show the file"},
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "bash", "arguments": '{"command": "cat build.log"}'},
        },
        {"role": "function", "name": "bash", "content": COLOURED},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == COLOURED


def test_small_shell_output_in_top_level_text_blocks_is_folded(tokenizer) -> None:
    messages = [
        {"role": "user", "content": "build it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "cargo build"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": COLOURED}]},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == [{"type": "text", "text": VISIBLE}]
    assert "router:shell_small_result:terminal_cleanup" in result.transforms_applied


def test_short_error_output_in_top_level_text_blocks_stays_verbatim(tokenizer) -> None:
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "pytest"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": FAILURE}]},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == [{"type": "text", "text": FAILURE}]


def test_log_marker_redeems_the_router_input_byte_for_byte() -> None:
    # Progress redraws and varied lines: the fold is weak, so the log
    # compressor wins and drops lines behind a retrieval marker. The marker
    # must redeem the bytes the router was given, redraws included.
    from headroom.cache.compression_store import get_compression_store, reset_compression_store
    from headroom.transforms.content_router import CompressionStrategy, _ccr_marker_hashes

    reset_compression_store()
    lines = []
    for i in range(120):
        lines.append(f"  {i % 100:3d}% downloading crate_{i} \r  done crate_{i} v0.{i}.0")
        lines.append(f"[INFO] compiled module_{i} in {i * 7 % 997}ms with {i * 13 % 41} warnings")
    log = "\n".join(lines) + "\n[ERROR] linker failed for target x86_64\n"

    out, _, chain, _ = ContentRouter(ContentRouterConfig())._apply_strategy_to_content(
        log, CompressionStrategy.LOG, ""
    )
    hashes = _ccr_marker_hashes(out)
    assert hashes, chain
    store = get_compression_store()
    for h in hashes:
        entry = store.retrieve(h)
        assert entry is not None
        assert entry.original_content == log


def test_breakpoint_before_trailing_text_keeps_the_result_unchanged(tokenizer) -> None:
    # Merged into one marked block, the breakpoint would also cover the
    # unmarked status text the client placed after it.
    content = [
        {"type": "text", "text": COLOURED, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "status: ok\n"},
    ]
    messages = [
        {"role": "user", "content": "build it"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "bash",
                    "input": {"command": "cargo build"},
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}],
        },
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True, prefix_replay_guaranteed=True
    )
    assert result.messages[2]["content"][0]["content"] == content


def test_failure_split_across_text_blocks_stays_verbatim(tokenizer) -> None:
    # One error indicator per fragment: only the whole result is a failure,
    # and the fold would overwrite the start of the first diagnostic.
    content = [
        {"type": "text", "text": "fatal: could not open the fixture\rDone\n"},
        {"type": "text", "text": "worker crash\n"},
    ]
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"command": "pytest"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": content},
    ]
    result = ContentRouter(ContentRouterConfig()).apply(
        messages, tokenizer, compress_user_messages=True
    )
    assert result.messages[2]["content"] == content


DIFF_WITH_CR = (
    "diff --git a/build.log b/build.log\n"
    "index 3f2a9c1..8b7d4e2 100644\n"
    "--- a/build.log\n"
    "+++ b/build.log\n"
    "@@ -1,4 +1,4 @@\n"
    " build started for target x86_64-unknown-linux-gnu\n"
    "-build failed\rretrying fetch from registry and waiting\n"
    "+build passed\rretrying fetch from registry and waiting\n"
    " build finished for target x86_64-unknown-linux-gnu\n"
    " artefacts written to target/release\n"
)


def _router_spying_on_lossy(monkeypatch, ccr: bool) -> tuple[ContentRouter, list[str]]:
    """A router that records STAGE 0's lossy re-entry and terminal cleanup."""
    import headroom.transforms.content_router as content_router_module

    config = ContentRouterConfig()
    config.ccr_enabled = config.ccr_inject_marker = ccr
    router = ContentRouter(config)
    calls: list[str] = []
    monkeypatch.setattr(
        content_router_module, "terminal_cleanup", lambda text: calls.append("terminal_cleanup")
    )
    apply_strategy = router._apply_strategy_to_content

    def spy(content, strategy, *args, **kwargs):
        if kwargs.get("_lossless_stage") is False:
            calls.append("lossy")
        return apply_strategy(content, strategy, *args, **kwargs)

    monkeypatch.setattr(router, "_apply_strategy_to_content", spy)
    return router, calls


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
def test_weak_diff_fold_ships_as_it_is(monkeypatch, ccr: bool) -> None:
    # A diff quotes file bytes: its weak index-strip fold ships unchanged, with
    # no lossy pass and no terminal cleanup of the quoted \r.
    from headroom.transforms.content_router import CompressionStrategy

    router, calls = _router_spying_on_lossy(monkeypatch, ccr)
    folded = DIFF_WITH_CR.replace("index 3f2a9c1..8b7d4e2 100644\n", "")
    assert len(folded) > len(DIFF_WITH_CR) / 2  # a weak fold

    out, _, chain, reversible = router._apply_strategy_to_content(
        DIFF_WITH_CR, CompressionStrategy.DIFF, ""
    )

    assert (out, chain, reversible) == (folded, ["lossless_diff"], True)
    assert "build failed\rretrying" in out
    assert calls == []


# A unified diff with no `index` line (so no `lossless_diff` fold) and a run of
# identical context lines (so a plain run fold applies); the deletion line holds a
# literal \r from the file.
DIFF_REDRAW_LINE = "-10% fetching\r20% fetching\n"
MISLABELLED_DIFF = (
    "--- a/progress.txt\n"
    "+++ b/progress.txt\n"
    "@@ -1,7 +1,7 @@\n"
    " header line of the progress file\n"
    + " unchanged context line of the progress file\n" * 5
    + DIFF_REDRAW_LINE
    + "+done fetching\n"
)


@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
def test_structural_diff_keeps_its_bytes_under_a_non_diff_strategy(monkeypatch, ccr: bool) -> None:
    # Only `_looks_like_diff` protects it: the strategy is TEXT and the fold is
    # not a `lossless_diff`. The weak fold must ship without a lossy pass or
    # terminal cleanup, with the deletion line's \r intact.
    from headroom.transforms.content_router import CompressionStrategy

    # The fixture is a patch `git apply` accepts: the hunk header counts its
    # old (context and `-`) and new (context and `+`) lines.
    body = MISLABELLED_DIFF.split("\n")[3:-1]
    old = sum(line[0] in " -" for line in body)
    new = sum(line[0] in " +" for line in body)
    assert MISLABELLED_DIFF.split("\n")[2] == f"@@ -1,{old} +1,{new} @@"

    router, calls = _router_spying_on_lossy(monkeypatch, ccr)
    folded, label = router._lossless_first(MISLABELLED_DIFF, CompressionStrategy.TEXT)
    assert label not in (None, "lossless_diff")
    assert DIFF_REDRAW_LINE in folded
    assert len(folded) > len(MISLABELLED_DIFF) / 2  # a weak fold

    out, _, chain, _ = router._apply_strategy_to_content(
        MISLABELLED_DIFF, CompressionStrategy.TEXT, ""
    )
    assert (out, chain) == (folded, [label])
    assert calls == []


# A non-shell tool result well below the lossy size floor, admitted only because
# its trailing blank lines fold losslessly; the fold keeps most of its bytes.
SMALL_WEAK_FOLD = "status: ok\nindexed 42 files in 0.8s\nwarnings: none\n" + "\n" * 30


@pytest.mark.parametrize("then_lossy", [False, True], ids=["fold-only", "lossless-then-lossy"])
@pytest.mark.parametrize("ccr", [True, False], ids=["ccr", "no-ccr"])
def test_weak_fold_below_the_size_floor_ships_without_a_lossy_pass(
    monkeypatch, tokenizer, ccr: bool, then_lossy: bool
) -> None:
    # The size floor keeps the lossy compressors off small blocks; the lossless
    # bypass must not let them back in through the weak-fold competition or
    # through Kompress layered on the fold.
    from headroom.transforms.content_router import CompressionStrategy

    config = ContentRouterConfig(lossless_then_lossy=then_lossy)
    config.ccr_enabled = config.ccr_inject_marker = ccr
    router = ContentRouter(config)
    folded, label = router._lossless_first(SMALL_WEAK_FOLD, CompressionStrategy.TEXT)
    assert label is not None
    assert len(SMALL_WEAK_FOLD) <= config.min_chars_for_block_compression
    assert len(folded) > len(SMALL_WEAK_FOLD) / 2  # a weak fold

    lossy_calls: list[str] = []
    apply_strategy = router._apply_strategy_to_content

    def stub_lossy(content, strategy, *args, **kwargs):
        if kwargs.get("_lossless_stage") is False:
            lossy_calls.append(content)
            return "status ok\n", 3, ["kompress"], False
        return apply_strategy(content, strategy, *args, **kwargs)

    def stub_kompress(content, *args, **kwargs):
        lossy_calls.append(content)
        return "status ok\n", 3

    monkeypatch.setattr(router, "_apply_strategy_to_content", stub_lossy)
    monkeypatch.setattr(router, "_try_ml_compressor", stub_kompress)
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "index_repo", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": SMALL_WEAK_FOLD}],
        },
    ]
    result = router.apply(messages, tokenizer, compress_user_messages=True)

    assert result.messages[1]["content"][0]["content"] == folded
    assert lossy_calls == []


@pytest.mark.parametrize("floor_first", [True, False], ids=["below-then-above", "above-then-below"])
def test_size_floor_policy_is_part_of_the_cache_key(monkeypatch, tokenizer, floor_first) -> None:
    # One router, one block, two floors: a result cached under one floor must
    # not answer a lookup under the other, in either order.
    from headroom.transforms.content_router import CompressionStrategy

    config = ContentRouterConfig(lossless_then_lossy=False)
    config.ccr_enabled = config.ccr_inject_marker = False
    router = ContentRouter(config)
    folded, _ = router._lossless_first(SMALL_WEAK_FOLD, CompressionStrategy.TEXT)
    apply_strategy = router._apply_strategy_to_content

    def stub_lossy(content, strategy, *args, **kwargs):
        if kwargs.get("_lossless_stage") is False:
            return "status ok\n", 3, ["kompress"], False
        return apply_strategy(content, strategy, *args, **kwargs)

    monkeypatch.setattr(router, "_apply_strategy_to_content", stub_lossy)
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "index_repo", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": SMALL_WEAK_FOLD}],
        },
    ]
    above = {True: len(SMALL_WEAK_FOLD) + 100, False: len(SMALL_WEAK_FOLD) - 1}
    expected = {True: folded, False: "status ok\n"}
    for below_floor in (floor_first, not floor_first):
        result = router.apply(
            messages,
            tokenizer,
            compress_user_messages=True,
            min_chars_for_block_compression=above[below_floor],
        )
        assert result.messages[1]["content"][0]["content"] == expected[below_floor]


def test_no_kompress_layer_on_a_strategy_result_below_the_size_floor(monkeypatch) -> None:
    # lossless_then_lossy layers Kompress on a SEARCH result; a block below the
    # lossy size floor keeps the strategy result without that layer.
    from headroom.transforms.content_router import _below_lossy_floor

    search = "".join(
        f"src/mod_{i}/file_{i}.py:{i * 7 + 3}:    v_{i} = run(cfg)\n" for i in range(30)
    )
    router = ContentRouter(ContentRouterConfig(lossless_then_lossy=True))
    ml_calls: list[str] = []

    def stub_kompress(content, *args, **kwargs):
        ml_calls.append(content)
        return "src\n", 1

    monkeypatch.setattr(router, "_try_ml_compressor", stub_kompress)
    assert "kompress" in router.compress(search).strategy_chain  # the layer runs above
    ml_calls.clear()

    with _below_lossy_floor(True):
        result = router.compress(search)

    assert "kompress" not in result.strategy_chain
    assert ml_calls == []


def test_no_relevance_split_on_a_block_below_the_size_floor(monkeypatch) -> None:
    # The relevance split Kompresses its low-relevance tail, so a block below
    # the lossy size floor keeps its fold instead of a smaller split.
    from headroom.transforms.content_router import _below_lossy_floor

    search = "".join(
        f"src/mod_{i}/file_{i}.py:{i * 7 + 3}:    v_{i} = run(cfg)\n" for i in range(30)
    )
    router = ContentRouter(ContentRouterConfig(lossless_then_lossy=False))
    split_calls: list[str] = []

    def stub_split(content, kind, query):
        split_calls.append(content)
        return "src\n"

    monkeypatch.setattr(router, "_relevance_split_compress", stub_split)
    assert "relevance_split" in router.compress(search, context="mod_3").strategy_chain
    split_calls.clear()

    with _below_lossy_floor(True):
        result = router.compress(search, context="mod_3")

    assert "relevance_split" not in result.strategy_chain
    assert split_calls == []
