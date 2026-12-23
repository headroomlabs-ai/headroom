"""The benchmark's shell emulator, request loop and replay must measure what Bash and the hook do."""

import ast
import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "orientation"))

import replay  # noqa: E402
import shell  # noqa: E402

FILES = {
    "billing/entry.py": "def invoice_due():\n    pass\n",
    "billing/legacy.py": "def invoice_due():\n    pass\n",
}
needs_rg = pytest.mark.skipif(not shutil.which("rg"), reason="the emulator runs ripgrep")


@needs_rg
@pytest.mark.parametrize(
    "command",
    [
        "rg -g entry.py invoice_due",
        "rg -g '!legacy.py' invoice_due",
        "grep -rn --include=entry.py invoice_due billing",
        "rg --files -g '**/entry.py'",
    ],
)
def test_search_honors_file_filters(command):
    out = shell.shell(command, FILES)
    assert "billing/entry.py" in out and "legacy" not in out


@needs_rg
@pytest.mark.parametrize("glob", ["billing/**/*.py", "billing/{entry,ledger}.py"])
def test_search_accepts_recursive_and_brace_globs(glob):
    files = FILES | {"billing/ledger.py": "invoice_due\n", "queue/entry.py": "invoice_due\n"}
    out = shell.shell(f"rg -g '{glob}' invoice_due", files)
    assert "billing/entry.py" in out and "billing/ledger.py" in out and "queue" not in out


@needs_rg
@pytest.mark.parametrize(
    "command,expected",
    [
        ("rg -l -g '!{billing,queue}/' invoice_due", "search/entry.py"),
        ("rg -l -g '!billing' invoice_due", "queue/entry.py\nsearch/entry.py"),
        ("rg -l -g '!billing' invoice_due billing", "billing/entry.py"),
        ("grep -rl --include='{entry,legacy}.py' invoice_due", "No matches"),
    ],
)
def test_search_filters_follow_each_tool(command, expected):
    files = dict.fromkeys(
        ["billing/entry.py", "queue/entry.py", "search/entry.py"], "invoice_due\n"
    )
    if "queue" not in expected:
        del files["queue/entry.py"]
    assert shell.shell(command, files) == expected


@needs_rg
def test_and_skips_after_failed_search():
    assert shell.shell("rg missing && cat billing/entry.py", FILES) == "No matches"
    assert "def invoice_due" in shell.shell("rg missing && ls ; cat billing/entry.py", FILES)


def test_openai_reasoning_survives_tool_rounds(monkeypatch):
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}

    def call(name, **arguments):
        return {
            "type": "function_call",
            "name": name,
            "arguments": json.dumps(arguments),
            "call_id": name,
        }

    outputs = iter([[reasoning, call("Read", path="billing/entry.py")], [call("Edit", path="x")]])
    sent = []

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def post(self, url, json):
            sent.append(copy.deepcopy(json))
            body = {"output": next(outputs), "usage": {"input_tokens": 1, "output_tokens": 1}}
            return shell.httpx.Response(200, json=body)

    monkeypatch.setattr(shell.httpx, "Client", Client)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    shell.trial(("gpt-test", 0, "base", None, None, FILES, [("billing/entry.py", "")]))
    assert "reasoning.encrypted_content" in sent[0]["include"]
    history = sent[1]["input"]
    assert history[1] == reasoning
    assert [x.get("call_id") for x in history[2:]] == ["Read", "Read"]


@pytest.mark.parametrize("agent_type,linked", [("general-purpose", 1), ("code-reviewer", 0)])
def test_replay_counts_only_excerpts_the_hook_would_send(
    tmp_path, monkeypatch, capsys, agent_type, linked
):
    root = tmp_path.resolve() / "repo"
    root.mkdir()
    sources = {
        "main.py": "from lib import parse_request\n\ndef handle_request(x):\n    return parse_request(x)\n",
        "lib.py": "def parse_request(x):\n    return x.strip()\n",
    }

    def record(second, block, **extra):
        return json.dumps(
            {
                "timestamp": f"2026-12-01T10:00:0{second}Z",
                "cwd": str(root),
                "message": {"content": [block]},
                **extra,
            }
        )

    records = []
    for path, src in sources.items():
        (root / path).write_text(src, newline="\n")
        use = {"type": "tool_use", "id": path, "name": "Read", "input": {"file_path": path}}
        records.append(record(1, use))
        result = {"type": "tool_result", "tool_use_id": path}
        records.append(record(2, result, toolUseResult={"file": {"content": src, "startLine": 1}}))
    dispatch = {"prompt": "Fix parse_request", "subagent_type": agent_type}
    records.append(record(3, {"type": "tool_use", "id": "d", "name": "Agent", "input": dispatch}))
    logs = tmp_path / "logs"
    (logs / "s" / "subagents").mkdir(parents=True)
    (logs / "s.jsonl").write_text("\n".join(records))
    child = logs / "s" / "subagents" / "c.jsonl"
    child.write_text(record(4, {"type": "text", "text": "ok"}))
    child.with_suffix(".meta.json").write_text(json.dumps({"toolUseId": "d"}))
    monkeypatch.setattr(sys, "argv", ["replay.py", "--excerpts"])
    replay.replay(root, logs, "2026-12-01", "2026-12-01")
    stats = ast.literal_eval(capsys.readouterr().out)
    assert stats.get("linked", 0) == linked
