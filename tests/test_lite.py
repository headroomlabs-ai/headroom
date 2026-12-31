"""Kompress-lite: rule examples, reproducibility, operator rules and router wiring."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from headroom import lite
from headroom.exceptions import ConfigurationError

ALL = lite.load()
RULES = [(f, r) for f in ALL.files for r in f.rules]

PYTEST_RUN = (
    "============================= test session starts ==============================\n"
    "platform linux -- Python 3.11.9, pytest-8.3.2, pluggy-1.5.0\n"
    "rootdir: /workspace\n"
    "collected 3 items\n"
    "tests/test_a.py::test_one PASSED                                         [ 33%]\n"
    "tests/test_a.py::test_two FAILED                                         [ 66%]\n"
    "tests/test_a.py::test_three PASSED                                       [100%]\n"
    "E   AssertionError: assert 1 == 2\n"
    "FAILED tests/test_a.py::test_two - AssertionError: assert 1 == 2\n"
    "========================= 1 failed, 2 passed in 0.12s ==========================\n"
)
# A passing run: failing ones under the error-protection cap stay verbatim (#847).
PYTEST_PASS = (
    "============================= test session starts ==============================\n"
    "platform linux -- Python 3.11.9, pytest-8.3.2, pluggy-1.5.0\n"
    "rootdir: /workspace\n"
    "collected 2 items\n"
    "tests/test_a.py::test_one PASSED                                         [ 50%]\n"
    "tests/test_a.py::test_three PASSED                                       [100%]\n"
    "============================== 2 passed in 0.12s ===============================\n"
)


@pytest.mark.parametrize("rule_file,rule", RULES, ids=[r.id for _, r in RULES])
def test_rule_examples(rule_file: lite.RuleFile, rule: lite.Rule) -> None:
    """Adding a rule with an example adds a test: each example must give exactly its `out`."""
    problems = lite.check(ALL)
    assert [p for p in problems if p.startswith(f"{rule.id} ")] == []


def test_failures_and_counts_survive() -> None:
    out = lite.compress(PYTEST_RUN, lite.load())
    for kept in (
        "tests/test_a.py::test_two FAILED",
        "E   AssertionError: assert 1 == 2",
        "FAILED tests/test_a.py::test_two - AssertionError: assert 1 == 2",
        "1 failed, 2 passed in 0.12s",
    ):
        assert kept in out
    assert "platform linux" not in out and "test_one PASSED" not in out


def test_error_lines_are_never_dropped(tmp_path: Path) -> None:
    rules = tmp_path / "greedy.yaml"
    rules.write_text("domain: greedy\nrules:\n  - id: greedy.all\n    drop: '.'\n")
    out = lite.compress("noise\nERROR: disk full\nmore noise\n", lite.load([str(rules)]))
    assert out == "ERROR: disk full\n"


@pytest.mark.parametrize(
    "text",
    [
        # Script output that shares words with cargo and pip progress lines.
        "Compiling report\nChecking database schema ... MISMATCH on users.email\n"
        "Adding user bob to admins\nVerifying backups: 3 missing\n",
        "Downloading dataset part 3\nObtaining lock on /var/db\n",
        # `npm pack --dry-run` lists what would be published as notices.
        "npm notice Tarball Contents\nnpm notice 20B index.js\nnpm notice 1.2kB package.json\n"
        "demo-1.0.0.tgz\n",
    ],
)
def test_lookalike_output_is_left_alone(text: str) -> None:
    assert lite.compress(text, lite.load()) == text


def test_output_is_never_emptied(tmp_path: Path) -> None:
    rules = tmp_path / "all.yaml"
    rules.write_text("domain: all\nrules:\n  - id: all.lines\n    drop: '^noise'\n")
    assert lite.compress("noise 1\nnoise 2\n", lite.load([str(rules)])) == "noise 1\nnoise 2\n"


def test_output_is_never_left_blank() -> None:
    notice = "npm notice New major version of npm available! 10.8.2 -> 11.0.0\n\n"
    assert lite.compress(notice, lite.load()) == notice


def test_install_where_everything_is_already_satisfied() -> None:
    log = "".join(f"Requirement already satisfied: pkg{i} in ./venv (1.{i})\n" for i in range(5))
    log += "Done\n"
    assert lite.compress(log, lite.load()) == "[5 already-satisfied requirements]\nDone\n"


@pytest.mark.parametrize("seed", ["0", "12345"])
def test_same_bytes_in_another_process(seed: str) -> None:
    """Stateless mode recomputes earlier turns in a fresh process: output must not vary."""
    here = lite.compress(PYTEST_RUN, lite.load())
    code = (
        "import sys; from headroom import lite; sys.stdout.write(lite.compress(sys.stdin.read()))"
    )
    env = {**os.environ, "PYTHONHASHSEED": seed}
    env.pop("HEADROOM_LITE_RULES", None)
    there = subprocess.run(
        [sys.executable, "-c", code],
        input=PYTEST_RUN,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout
    assert there == here != PYTEST_RUN


def test_operator_rule_file_changes_the_version(tmp_path: Path) -> None:
    extra = tmp_path / "ours.yaml"
    extra.write_text(
        textwrap.dedent(
            """\
            domain: ours
            rules:
              - id: ours.heartbeat
                drop: '^heartbeat ok$'
                examples: [{in: "heartbeat ok\\nstarted\\n", out: "started\\n"}]
            """
        )
    )
    builtin, with_ours = lite.load(), lite.load([str(tmp_path)])
    assert with_ours.version != builtin.version
    assert lite.compress("heartbeat ok\nstarted\n", with_ours) == "started\n"
    assert lite.check(with_ours) == []


@pytest.mark.parametrize(
    "rule",
    [
        "drop: '('",
        "rewrite: '(foo)'\n    to: '\\2'",
        "rewrite: '(?P<status>OK)'\n    to: '\\g<statuz>'",
        "drop: '^tool:'\n    allow_error: \"false\"",
        "drop: '^tool:'\n    keep_first: 1",
        "drop: null",
        "rewrite: '(foo)'\n    to: null",
    ],
    ids=[
        "bad-regex",
        "bad-group-reference",
        "bad-named-group-reference",
        "quoted-boolean-flag",
        "non-boolean-flag",
        "null-drop-pattern",
        "null-rewrite-target",
    ],
)
def test_bad_rule_file_fails_at_load_and_names_the_file(tmp_path: Path, rule: str) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"rules:\n  - id: bad.rule\n    {rule}\n")
    with pytest.raises(ConfigurationError, match=r"bad\.rule.*bad\.yaml"):
        lite.load([str(bad)])


def test_drop_rule_ignores_a_leftover_non_string_to(tmp_path: Path) -> None:
    # A drop never uses `to`; an unquoted date left there must not break the
    # ruleset version (JSON) that `headroom lite check` and the router compute.
    extra = tmp_path / "ours.yaml"
    extra.write_text("rules:\n  - id: ours.noise\n    drop: '^noise$'\n    to: 2026-12-19\n")
    rules = lite.load([str(extra)])
    assert rules.version
    assert lite.compress("noise\nkeep\n", rules) == "keep\n"


@pytest.mark.parametrize(
    "text",
    [
        "scope: false\nrules: [{id: ok.rule, drop: '^noise'}]",
        "scope: {}\nrules: [{id: ok.rule, drop: '^noise'}]",
        "scope: ''\nrules: [{id: ok.rule, drop: '^noise'}]",
        "domain: false\nrules: [{id: ok.rule, drop: '^noise'}]",
        "rules: [{id: true, drop: '^noise'}]",
    ],
    ids=["false-scope", "mapping-scope", "empty-string-scope", "false-domain", "boolean-id"],
)
def test_wrongly_typed_file_field_fails_at_load_and_names_the_file(
    tmp_path: Path, text: str
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(text + "\n")
    with pytest.raises(ConfigurationError, match=r"bad\.yaml"):
        lite.load([str(bad)])


def test_null_rule_entry_fails_at_load_and_names_the_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("rules: [null]\n")
    with pytest.raises(ConfigurationError, match=r"bad\.yaml"):
        lite.load([str(bad)])


@pytest.mark.parametrize(
    "examples",
    ["[null]", "'not a list'", "[{in: a, out: b}, 3]", "false", "0", "{}", "''", "null"],
)
def test_malformed_examples_fail_at_load_and_name_the_file_and_rule(
    tmp_path: Path, examples: str
) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        f"rules:\n  - id: broken.example\n    drop: '^noise'\n    examples: {examples}\n"
    )
    with pytest.raises(ConfigurationError, match=r"broken\.example.*bad\.yaml"):
        lite.load([str(bad)])


def _openai_turn(output: str, tool: str = "bash") -> list[dict]:
    return [
        {"role": "user", "content": "install"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": tool, "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": output},
        {"role": "user", "content": "next"},
    ]


def _anthropic_turn(output: str, tool: str = "Bash") -> list[dict]:
    return [
        {"role": "user", "content": "install"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": tool,
                    "input": {"command": "pip install foo"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": output},
                {"type": "text", "text": "next"},
            ],
        },
    ]


def _tool_output(messages: list[dict]) -> str:
    for m in messages:
        if m["role"] == "tool":
            return m["content"]
        if isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    return b["content"]
    raise AssertionError("no tool output in messages")


@pytest.mark.parametrize("shape", [_openai_turn, _anthropic_turn], ids=["openai", "anthropic"])
def test_router_applies_rules_only_when_enabled(shape, monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.tokenizer import Tokenizer
    from headroom.tokenizers.estimator import EstimatingTokenCounter
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    pip_log = (
        "".join(f"Requirement already satisfied: pkg{i} in ./venv (1.{i})\n" for i in range(80))
        + "Successfully installed foo-1.0\n"
    )

    def route() -> str:
        router = ContentRouter(ContentRouterConfig(enable_kompress=False))
        return _tool_output(
            router.apply(shape(pip_log), Tokenizer(EstimatingTokenCounter())).messages
        )

    monkeypatch.delenv("HEADROOM_LITE", raising=False)
    assert "Requirement already satisfied: pkg5 " in route()
    monkeypatch.setenv("HEADROOM_LITE", "1")
    out = route()
    assert "Requirement already satisfied" not in out
    assert "Successfully installed foo-1.0" in out


def test_tool_output_compresses_the_same_in_the_next_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn N+1 resends turn N's tool result; its bytes must not change or the prefix cache misses."""
    from headroom.tokenizer import Tokenizer
    from headroom.tokenizers.estimator import EstimatingTokenCounter
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    monkeypatch.setenv("HEADROOM_LITE", "1")
    turn_n = _anthropic_turn(PYTEST_PASS)
    turn_n1 = turn_n + [
        {"role": "assistant", "content": "One test fails; fixing it."},
        {"role": "user", "content": "go on"},
    ]

    def first_output(messages: list[dict]) -> str:
        router = ContentRouter(ContentRouterConfig(enable_kompress=False))
        return _tool_output(router.apply(messages, Tokenizer(EstimatingTokenCounter())).messages)

    before, after = first_output(turn_n), first_output(turn_n1)
    assert before == after
    assert "platform linux" not in before


@pytest.mark.parametrize(
    "tool,command",
    [("Read", "/w/x.py"), ("Bash", "cat /w/x.log")],
    ids=["read-tool", "shell-cat"],
)
def test_router_leaves_file_reads_alone(
    tool: str, command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agents patch file contents by exact match, with or without HEADROOM_PROTECT_READS."""
    from headroom.tokenizer import Tokenizer
    from headroom.tokenizers.estimator import EstimatingTokenCounter
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    monkeypatch.setenv("HEADROOM_LITE", "1")
    monkeypatch.delenv("HEADROOM_PROTECT_READS", raising=False)
    messages = _anthropic_turn(PYTEST_PASS)
    messages[1]["content"][0].update(name=tool, input={"command": command, "file_path": command})
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    out = _tool_output(router.apply(messages, Tokenizer(EstimatingTokenCounter())).messages)
    assert "platform linux" in out


def test_router_leaves_frozen_slots_alone_under_net_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """The net-cost gate prices only its own edits; a cached tool result stays byte-exact."""
    from headroom.tokenizer import Tokenizer
    from headroom.tokenizers.estimator import EstimatingTokenCounter
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    monkeypatch.setenv("HEADROOM_LITE", "1")
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    messages = _openai_turn(PYTEST_PASS) + [
        {"role": "assistant", "content": "x " * 4000},
        {"role": "user", "content": "go on"},
    ]
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    result = router.apply(messages, Tokenizer(EstimatingTokenCounter()), frozen_message_count=4)
    assert _tool_output(result.messages) == PYTEST_PASS


@pytest.mark.parametrize("shape", [_openai_turn, _anthropic_turn], ids=["openai", "anthropic"])
def test_small_mcp_result_stays_verbatim(shape, monkeypatch: pytest.MonkeyPatch) -> None:
    """Core keeps short MCP results byte-exact; Lite must not edit them first."""
    from headroom.tokenizer import Tokenizer
    from headroom.tokenizers.estimator import EstimatingTokenCounter
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    monkeypatch.setenv("HEADROOM_LITE", "1")
    output = (
        "npm notice New major version of npm available! 10.8.2 -> 11.0.0\nadded 1 package in 1s\n"
    )
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    result = router.apply(shape(output, "mcp__example__logs"), Tokenizer(EstimatingTokenCounter()))
    assert _tool_output(result.messages) == output
    assert "router:kompress_lite" not in result.transforms_applied


def test_rewrite_that_empties_an_error_line_keeps_it(tmp_path: Path) -> None:
    """An emptying rewrite removes lines like a drop, so it honours the same error guard."""
    (tmp_path / "tool.yaml").write_text(
        "rules:\n  - id: tool.status\n    rewrite: '^tool: .*'\n    to: ''\n"
    )
    rules = lite.load([str(tmp_path)])
    text = "tool: syncing\ntool: ERROR: disk full\ndone\n"
    assert lite.compress(text, rules) == "tool: ERROR: disk full\ndone\n"


def test_rewrite_that_expands_to_empty_keeps_the_error_line(tmp_path: Path) -> None:
    """The guard judges the line a rewrite produces, not its template: '\\1' can expand to ''."""
    (tmp_path / "tool.yaml").write_text(
        "rules:\n  - id: tool.status\n    rewrite: '^tool: (?:ERROR: disk full)(ok)?$'\n"
        "    to: '\\1'\n"
    )
    rules = lite.load([str(tmp_path)])
    text = "tool: ERROR: disk full\ndone\n"
    assert lite.compress(text, rules) == text


def test_whitespace_normalization_keeps_a_blank_separator(tmp_path: Path) -> None:
    """A rewrite that only shortens a spaces-only line must not delete the separator."""
    (tmp_path / "ws.yaml").write_text(
        "rules:\n  - id: ws.collapse\n    rewrite: ' {2,}'\n    to: ' '\n"
    )
    rules = lite.load([str(tmp_path)])
    assert lite.compress("Summary\n    \nDetails", rules) == "Summary\n \nDetails"


def _route(messages: list[dict], router=None, **kwargs):
    from headroom.tokenizer import Tokenizer
    from headroom.tokenizers.estimator import EstimatingTokenCounter
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    router = router or ContentRouter(ContentRouterConfig(enable_kompress=False))
    return router.apply(messages, Tokenizer(EstimatingTokenCounter()), **kwargs)


_PIP_NOISE = "".join(
    f"Requirement already satisfied: pkg{i} in ./venv (1.{i})\n" for i in range(40)
)


@pytest.mark.parametrize("shape", ["anthropic-is-error", "openai-traceback"])
def test_router_leaves_protected_error_outputs_alone(
    shape: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed tool calls stay verbatim (#847); Lite must not edit them before that guard."""
    monkeypatch.setenv("HEADROOM_LITE", "1")
    if shape == "anthropic-is-error":
        output = _PIP_NOISE + "build stopped\n"
        messages = _anthropic_turn(output)
        messages[2]["content"][0]["is_error"] = True
    else:
        output = (
            _PIP_NOISE + "Traceback (most recent call last):\n"
            '  File "x.py", line 1\nValueError: bad input\n'
        )
        messages = _openai_turn(output)
    result = _route(messages)
    assert _tool_output(result.messages) == output
    assert "router:kompress_lite" not in result.transforms_applied


def test_router_keeps_a_cache_breakpoint_on_an_earlier_sub_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lite re-wraps a list into one block; a marker on a non-final block must not vanish."""
    monkeypatch.setenv("HEADROOM_LITE", "1")
    content = [
        {"type": "text", "text": _PIP_NOISE, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Successfully installed foo-1.0\n"},
    ]
    # Prefix replay lets a fresh, marked tool_result past the per-block cache guard.
    result = _route(_anthropic_turn(content), prefix_replay_guaranteed=True)  # type: ignore[arg-type]
    assert _tool_output(result.messages) == content
    assert "router:kompress_lite" not in result.transforms_applied


def test_lite_edit_survives_a_downstream_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cold (cache miss, downstream rejects) and warm (skip-cache hit) send the same bytes."""
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    monkeypatch.setenv("HEADROOM_LITE", "1")
    words = ["alpha", "river", "stone", "maple", "cloud", "ember", "quartz", "delta"]
    body = "".join(" ".join(words[(i + j) % 8] for j in range(12)) + f" {i}\n" for i in range(80))
    output = "npm notice New major version of npm available! 10.8.2 -> 11.0.0\n" + body
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    cold = _tool_output(_route(_openai_turn(output), router).messages)
    warm = _tool_output(_route(_openai_turn(output), router).messages)
    assert cold == warm
    assert "npm notice" not in cold


@pytest.mark.parametrize("can_publish", [True, False], ids=["saved", "quota-refused"])
@pytest.mark.parametrize("shape", [_openai_turn, _anthropic_turn], ids=["openai", "anthropic"])
def test_no_lite_cut_without_a_saved_original(
    shape, can_publish: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No cut without a way back: when the file quota refuses the original, nothing is cut."""
    from headroom.ccr_files import FileRetrieval
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
    from tests.test_ccr_files import output as json_output

    monkeypatch.setenv("HEADROOM_LITE", "1")
    text = "npm notice New major version of npm available! 10.8.2 -> 11.0.0\n" + json_output()
    files = FileRetrieval(tmp_path, tmp_path, 60, max_bytes=100000 if can_publish else 1)
    router = ContentRouter(
        ContentRouterConfig(
            enable_kompress=False, file_retrieval=files, smart_crusher_with_compaction=False
        )
    )
    result = _route(shape(text), router)
    sent = _tool_output(result.messages)
    if can_publish:
        assert "npm notice" not in sent
        assert "router:kompress_lite" in result.transforms_applied
    else:
        assert sent == text
        assert result.tokens_after == result.tokens_before
