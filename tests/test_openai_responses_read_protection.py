"""Regression tests: file reads over the OpenAI Responses API path must stay verbatim.

Copilot CLI (and other Responses-native harnesses) read files two ways:

1. A first-class ``view`` tool (the Copilot equivalent of Claude Code's ``Read``)
   whose output is raw file content the model will byte-patch against.
2. Shell reads through ``bash`` (``cat``/``nl``/``sed -n`` …), which the
   chat/Anthropic path protects via ``HEADROOM_PROTECT_READS`` read-command
   detection in ``ContentRouter``.

The Responses compression-units path historically protected neither: only
``DEFAULT_EXCLUDE_TOOLS`` names were honored, and ``HEADROOM_PROTECT_READS``
was never consulted. Lossy (Kompress) compression of a fresh file read garbles
exactly the bytes the model needs for line-precise edits, forcing re-reads
(turn inflation) — the harm read protection exists to prevent.
"""

from __future__ import annotations

import json
from types import MethodType, SimpleNamespace

import pytest

from headroom.proxy.handlers.openai import OpenAIHandlerMixin
from headroom.transforms.content_router import (
    CompressionStrategy,
    ContentRouter,
    RouterCompressionResult,
)


class TokenCounter:
    def count_text(self, text: str) -> int:
        return len(text.split())


def _handler_with_router(router: ContentRouter) -> OpenAIHandlerMixin:
    handler = OpenAIHandlerMixin()
    handler.openai_pipeline = SimpleNamespace(transforms=[router])
    handler.openai_provider = SimpleNamespace(
        get_token_counter=lambda _model: TokenCounter(),
    )
    return handler


def _lossy_router() -> ContentRouter:
    """Router whose compress() always 'lossy-compresses' any candidate it sees."""

    router = ContentRouter()

    def compress(self, content: str, **_kwargs):
        return RouterCompressionResult(
            compressed="kept words",
            original=content,
            strategy_used=CompressionStrategy.KOMPRESS,
        )

    router.compress = MethodType(compress, router)
    return router


def _run(handler: OpenAIHandlerMixin, payload: dict):
    return handler._compress_openai_responses_live_text_units_with_router(
        payload,
        model="gpt-5",
        request_id="req_read_protection",
    )


_FILE_CONTENT = "\n".join(
    f"## Section {i}\nSome roadmap prose line {i} with enough words to matter" for i in range(90)
)

_NL_OUTPUT = "\n".join(
    f"{i}\tline {i} of the roadmap file with a handful of words in it" for i in range(1, 110)
)


def test_responses_view_tool_read_stays_verbatim():
    """Copilot's `view` tool returns raw file bytes: never lossy-compress them."""
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_view",
                "name": "view",
                "arguments": '{"path": "/repo/ROADMAP.md"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_view",
                "output": _FILE_CONTENT,
            },
        ],
    }

    new_payload, _modified, _saved, _t, _u, _s, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == _FILE_CONTENT


@pytest.mark.parametrize(
    "command",
    [
        "nl -ba .overlay/ROADMAP.md | sed -n '1,75p'",
        "git show --no-color HEAD:.overlay/ROADMAP.md -- | nl -ba",
    ],
)
def test_responses_bash_read_command_stays_verbatim_when_protect_reads(monkeypatch, command):
    """HEADROOM_PROTECT_READS=1 must cover bash file reads on the Responses path too."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_bash",
                "name": "bash",
                "arguments": json.dumps({"command": command}),
            },
            {
                "type": "function_call_output",
                "call_id": "call_bash",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, _modified, _saved, _t, _u, _s, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == _NL_OUTPUT


def test_responses_excluded_read_tool_stays_verbatim_control():
    """Control: Claude-style `Read` outputs are already protected today."""
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_read",
                "name": "Read",
                "arguments": '{"file_path": "/repo/ROADMAP.md"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_read",
                "output": _FILE_CONTENT,
            },
        ],
    }

    new_payload, _modified, _saved, _t, _u, _s, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == _FILE_CONTENT


def test_responses_bash_read_compresses_when_protect_reads_disabled(monkeypatch):
    """Control: with HEADROOM_PROTECT_READS unset/0, bash reads stay compressible."""
    monkeypatch.delenv("HEADROOM_PROTECT_READS", raising=False)
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_bash",
                "name": "bash",
                "arguments": '{"command": "cat src/main.py"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_bash",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert modified is True
    assert new_payload["input"][1]["output"] == "kept words"


def test_responses_non_read_bash_command_still_compresses(monkeypatch):
    """Protection is type-specific: test/build/search output stays compressible."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_test",
                "name": "bash",
                "arguments": '{"command": "uv run pytest tests/ -q"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_test",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert modified is True
    assert new_payload["input"][1]["output"] == "kept words"


def test_responses_lockfile_read_stays_compressible(monkeypatch):
    """Lockfiles are tool-regenerated, never byte-patched: the command-level
    carve-out keeps `cat uv.lock` compressible even with protection on."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_lock",
                "name": "bash",
                "arguments": '{"command": "cat uv.lock"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_lock",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert modified is True
    assert new_payload["input"][1]["output"] == "kept words"


def test_responses_local_shell_call_read_stays_verbatim(monkeypatch):
    """Codex native shell: local_shell_call.action.command (argv) read protected."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "local_shell_call",
                "call_id": "call_lsc",
                "action": {"type": "exec", "command": ["nl", "-ba", "ROADMAP.md"]},
            },
            {
                "type": "local_shell_call_output",
                "call_id": "call_lsc",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == _NL_OUTPUT


def test_responses_view_output_content_part_array_stays_verbatim():
    """`view` output shaped as a content-part array is protected byte-exactly,
    including non-text parts."""
    handler = _handler_with_router(_lossy_router())
    parts = [
        {"type": "output_text", "text": _FILE_CONTENT},
        {"type": "refusal", "refusal": "n/a"},
    ]
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_view",
                "name": "view",
                "arguments": '{"path": "/repo/ROADMAP.md"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_view",
                "output": parts,
            },
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == parts


def test_responses_view_json_shaped_output_stays_byte_exact():
    """Even JSON-shaped `view` output is verbatim: the byte-exact contract beats
    the lossless JSON minification other excluded tools accept."""
    handler = _handler_with_router(_lossy_router())
    pretty_json = "\n".join(
        ["{"] + [f'  "key_{i}": {i},' for i in range(120)] + ['  "end": true', "}"]
    )
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_view",
                "name": "view",
                "arguments": '{"path": "/repo/data.json"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_view",
                "output": pretty_json,
            },
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == pretty_json


def test_responses_malformed_arguments_do_not_break_extraction(monkeypatch):
    """Malformed function_call arguments yield no command -> normal compression."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_bad",
                "name": "bash",
                "arguments": "{not json at all",
            },
            {
                "type": "function_call_output",
                "call_id": "call_bad",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert modified is True
    assert new_payload["input"][1]["output"] == "kept words"


def test_responses_protected_read_survives_cross_turn_dedup(monkeypatch):
    """A repeated protected read must not be replaced by a [↑…] dedup pointer."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    router = _lossy_router()
    router._cross_turn_dedup_enabled = True
    handler = _handler_with_router(router)
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_r1",
                "name": "bash",
                "arguments": '{"command": "nl -ba ROADMAP.md"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_r1",
                "output": _NL_OUTPUT,
            },
            {
                "type": "function_call",
                "call_id": "call_r2",
                "name": "bash",
                "arguments": '{"command": "nl -ba ROADMAP.md"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_r2",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == _NL_OUTPUT
    assert new_payload["input"][3]["output"] == _NL_OUTPUT


def test_responses_read_tool_survives_cross_turn_dedup():
    """A repeated `read` tool result is not a [↑…] pointer either (#5064)."""
    router = _lossy_router()
    router._cross_turn_dedup_enabled = True
    handler = _handler_with_router(router)
    items = []
    for call_id in ("call_r1", "call_r2"):
        items.append(
            {"type": "function_call", "call_id": call_id, "name": "read", "arguments": "{}"}
        )
        items.append({"type": "function_call_output", "call_id": call_id, "output": _NL_OUTPUT})
    # A compressible output, so the units path does not return before the dedup.
    items.append(
        {
            "type": "function_call",
            "call_id": "call_t",
            "name": "bash",
            "arguments": '{"command": "pytest -q"}',
        }
    )
    items.append({"type": "function_call_output", "call_id": "call_t", "output": _FILE_CONTENT})

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, {"model": "gpt-5", "input": items})

    assert new_payload["input"][1]["output"] == _NL_OUTPUT
    assert new_payload["input"][3]["output"] == _NL_OUTPUT


def test_responses_excluded_list_output_does_not_raise():
    """An excluded tool's content-part output takes the list branch without
    raising and is forwarded unchanged."""
    handler = _handler_with_router(_lossy_router())
    parts = [{"type": "output_text", "text": _FILE_CONTENT}]
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_read",
                "name": "Read",
                "arguments": '{"file_path": "/repo/ROADMAP.md"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_read",
                "output": parts,
            },
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == parts


def test_responses_read_command_with_releasable_json_output_compresses(monkeypatch):
    """Content gate: a read command whose output is confidently DATA (JSON array)
    is released to compression even with HEADROOM_PROTECT_READS=1."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    json_output = "[" + ",".join(f'{{"line": {i}, "text": "value {i}"}}' for i in range(60)) + "]"
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_json",
                "name": "bash",
                "arguments": '{"command": "cat data.json"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_json",
                "output": json_output,
            },
        ],
    }

    new_payload, modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert modified is True
    assert new_payload["input"][1]["output"] == "kept words"


def test_responses_local_shell_call_string_command_read_stays_verbatim(monkeypatch):
    """local_shell_call with a string (not argv) command is also covered."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "local_shell_call",
                "call_id": "call_lsc_str",
                "action": {"type": "exec", "command": "cat src/app.py"},
            },
            {
                "type": "local_shell_call_output",
                "call_id": "call_lsc_str",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == _NL_OUTPUT


def test_responses_read_protected_output_is_forwarded_unchanged(monkeypatch):
    """A read-protected output does not raise and reaches the model verbatim."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_dbg",
                "name": "bash",
                "arguments": '{"command": "nl -ba ROADMAP.md"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_dbg",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1]["output"] == _NL_OUTPUT


def test_responses_read_scan_tolerates_non_dict_and_missing_call_id(monkeypatch):
    """The producer scan must skip non-dict items and calls without a string
    call_id without breaking normal compression."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            "a bare string item",
            {
                "type": "function_call",
                "name": "bash",
                "arguments": '{"command": "cat src/app.py"}',
            },
            {
                "type": "function_call",
                "call_id": 42,
                "name": "bash",
                "arguments": '{"command": "cat src/app.py"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_x",
                "output": _NL_OUTPUT,
            },
        ],
    }

    new_payload, modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert modified is True
    assert new_payload["input"][0] == "a bare string item"
    assert new_payload["input"][3]["output"] == "kept words"


def _codex_exec_call(call_id: str, *commands: str) -> dict:
    """Codex code-mode `exec` custom tool call, as Codex 0.15x sends it."""
    import json as _json

    script = "".join(
        "const r{i} = await tools.exec_command({args});\ntext(r{i}.output);\n".format(
            i=i,
            args=_json.dumps({"cmd": cmd, "workdir": "/repo", "yield_time_ms": 10000}),
        )
        for i, cmd in enumerate(commands)
    )
    return {"type": "custom_tool_call", "call_id": call_id, "name": "exec", "input": script}


def _codex_exec_output(call_id: str, text: str) -> dict:
    return {
        "type": "custom_tool_call_output",
        "call_id": call_id,
        "output": [
            {"type": "input_text", "text": "Script completed\nWall time 0.1 seconds\nOutput:\n"},
            {"type": "input_text", "text": text},
        ],
    }


def test_custom_tool_call_commands_parses_codex_exec_input():
    from headroom.transforms.content_router import _custom_tool_call_commands

    call = _codex_exec_call("c", "sed -n '1,80p' tenacity/wait.py", "rg -n 'def f' src")
    assert _custom_tool_call_commands(call["input"]) == [
        "sed -n '1,80p' tenacity/wait.py",
        "rg -n 'def f' src",
    ]
    # Braces and quotes inside the command must not break the JSON scan.
    awk = _codex_exec_call("c", "awk 'NR >= 3 {printf \"%4d: %s\\n\", NR, $0}' f.py")
    assert _custom_tool_call_commands(awk["input"]) == [
        "awk 'NR >= 3 {printf \"%4d: %s\\n\", NR, $0}' f.py"
    ]


def test_custom_tool_call_commands_ignores_other_shapes():
    from headroom.transforms.content_router import _custom_tool_call_commands

    assert _custom_tool_call_commands(None) == []
    assert _custom_tool_call_commands({"cmd": "cat f"}) == []
    assert _custom_tool_call_commands("*** Begin Patch\n*** Update File: f.py\n") == []


def test_custom_tool_call_commands_marks_non_literal_cmd_unknown():
    """A cmd that is not a whole string literal may still be a read: None, not skipped."""
    from headroom.transforms.content_router import _custom_tool_call_commands

    for script in (
        "tools.exec_command(notJson)",
        "tools.exec_command({cmd: someVariable})",
        "tools.exec_command({cmd: `cat ${f}`})",
        'tools.exec_command({cmd:"c"+"at f"})',
        "tools.exec_command({cmd: 'c' + 'at f', workdir: '/repo'})",
        'tools.exec_command({cmd: "cat f".trim()})',
        'tools.exec_command({cmd: "c\\x61t f"})',
        'tools.exec_command({cmd: "c\\u0061t f"})',
    ):
        assert _custom_tool_call_commands(script) == [None], script
    # The known commands around an unknown one are still returned, in order.
    assert _custom_tool_call_commands(
        'tools.exec_command({cmd: "ls"}); tools.exec_command({cmd: "c" + "at f"});'
    ) == ["ls", None]


def test_custom_tool_call_commands_parses_javascript_object_literals():
    """Codex usually writes the argument as a JS literal, not JSON (bare `cmd` key)."""
    from headroom.transforms.content_router import _custom_tool_call_commands

    script = (
        'const a = await tools.exec_command({cmd:"cat /tmp/app.js","workdir":"/tmp"});\n'
        "const b = await tools.exec_command({cmd: 'sed -n \\'1,80p\\' f.py', workdir: '/repo'});\n"
        "const c = await tools.exec_command({ workdir: '/repo', cmd: `nl -ba f.py` });\n"
        'const d = await tools.exec_command({cmd: "rg -n \\"def f\\" src", yield_time_ms: 1000});\n'
        "const e = await tools.exec_command({'cmd': 'head -n 5 f.py'});\n"
    )
    assert _custom_tool_call_commands(script) == [
        "cat /tmp/app.js",
        "sed -n '1,80p' f.py",
        "nl -ba f.py",
        'rg -n "def f" src',
        "head -n 5 f.py",
    ]


def test_responses_codex_exec_javascript_literal_read_stays_verbatim(monkeypatch):
    """The same read with Codex's usual bare-key argument must also stay verbatim."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    output = _codex_exec_output("call_exec", _NL_OUTPUT)
    call = {
        "type": "custom_tool_call",
        "call_id": "call_exec",
        "name": "exec",
        "input": (
            'const r = await tools.exec_command({cmd: "nl -ba tenacity/wait.py | '
            'sed -n \'20,115p\'", workdir: "/repo", yield_time_ms: 10000});\n'
            "text(r.output);\n"
        ),
    }
    payload = {"model": "gpt-5", "input": [call, output]}

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1] == output


def test_responses_codex_exec_concatenated_cmd_stays_verbatim(monkeypatch):
    """`"c" + "at f"` runs `cat f`: an unparsed cmd must not release the read."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    output = _codex_exec_output("call_exec", _NL_OUTPUT)
    call = {
        "type": "custom_tool_call",
        "call_id": "call_exec",
        "name": "exec",
        "input": (
            'const r = await tools.exec_command({cmd: "c" + "at tenacity/wait.py", '
            'workdir: "/repo"});\n'
            "text(r.output);\n"
        ),
    }
    payload = {"model": "gpt-5", "input": [call, output]}

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1] == output


def test_responses_codex_exec_read_stays_verbatim(monkeypatch):
    """Codex's `exec` custom tool: a sed/nl file read must reach the model verbatim."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    output = _codex_exec_output("call_exec", _NL_OUTPUT)
    payload = {
        "model": "gpt-5",
        "input": [
            _codex_exec_call("call_exec", "nl -ba tenacity/wait.py | sed -n '20,115p'"),
            output,
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1] == output


def test_responses_codex_exec_script_with_a_read_among_commands_stays_verbatim(monkeypatch):
    """One script, one output: protect it when any command in the script is a read."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    output = _codex_exec_output("call_multi", _NL_OUTPUT)
    payload = {
        "model": "gpt-5",
        "input": [
            _codex_exec_call(
                "call_multi", "git status --short", "sed -n '1,130p' tenacity/wait.py"
            ),
            output,
        ],
    }

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1] == output


def test_responses_codex_exec_test_output_still_compresses(monkeypatch):
    """Control: a Codex `exec` running tests is not a read and stays compressible."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    payload = {
        "model": "gpt-5",
        "input": [
            _codex_exec_call("call_pytest", "python3 -m pytest -q tests/test_wait.py"),
            _codex_exec_output("call_pytest", _NL_OUTPUT),
        ],
    }

    new_payload, modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert modified is True
    assert new_payload["input"][1] != _codex_exec_output("call_pytest", _NL_OUTPUT)


# 40 line-numbered lines of Rust: the detector calls it code on its own, but a
# JSON envelope around it reads as a releasable JSON document.
_RUST_NL = "".join(
    f"{i:6d}\tpub fn f{i}(x: Option<Vec<u8>>) -> usize {{ x.map_or(0, |v| v.len()) }}\n"
    for i in range(1, 41)
)


def _exec_envelope(output: str) -> str:
    """What Codex prints for `text(r)`: the whole exec_command result."""
    return json.dumps(
        {
            "chunk_id": "6c7260",
            "wall_time_seconds": 0.0,
            "exit_code": 0,
            "original_token_count": 900,
            "output": output,
        }
    )


def test_read_gate_judges_codex_exec_envelope_by_its_output():
    """Bare, listed or behind the `Output:` preamble: the verdict is the output's."""
    from headroom.transforms.content_router import _read_output_should_be_protected as protect

    data = json.dumps(
        {
            "name": "app",
            "dependencies": [{"name": f"pkg{i}", "version": "1.0.0"} for i in range(30)],
        },
        indent=2,
    )
    assert protect(_RUST_NL) is True
    assert protect(data) is False
    for output in (_RUST_NL, data):
        envelope = _exec_envelope(output)
        expected = protect(output)
        assert protect(envelope) is expected
        assert protect(json.dumps([json.loads(envelope)] * 2)) is expected
        assert (
            protect("Script completed\nWall time 0.1 seconds\nOutput:\n\n" + envelope) is expected
        )


def test_responses_codex_exec_whole_result_read_stays_verbatim(monkeypatch):
    """`text(r)` sends the exec envelope; the code read inside must stay verbatim."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    call = _codex_exec_call("call_exec", "nl -ba src/models.rs | sed -n '1,400p'")
    call["input"] = call["input"].replace("text(r0.output)", "text(r0)")
    output = _codex_exec_output("call_exec", _exec_envelope(_RUST_NL))
    payload = {"model": "gpt-5", "input": [call, output]}

    new_payload, _modified, _s, _t, _u, _c, _a = _run(handler, payload)

    assert new_payload["input"][1] == output


def test_responses_codex_exec_read_output_forms_are_equivalent(monkeypatch):
    """Printing `r.output` or the whole result protects the same file read."""
    monkeypatch.setenv("HEADROOM_PROTECT_READS", "1")
    handler = _handler_with_router(_lossy_router())
    command = "nl -ba src/models.rs | sed -n '1,400p'"
    plain_output = _codex_exec_output("call_plain", _RUST_NL)
    whole_output = _codex_exec_output("call_whole", _exec_envelope(_RUST_NL))
    whole_call = _codex_exec_call("call_whole", command)
    whole_call["input"] = whole_call["input"].replace("text(r0.output)", "text(r0)")

    plain_result, plain_modified, *_ = _run(
        handler,
        {
            "model": "gpt-5",
            "input": [_codex_exec_call("call_plain", command), plain_output],
        },
    )
    whole_result, whole_modified, *_ = _run(
        handler, {"model": "gpt-5", "input": [whole_call, whole_output]}
    )

    assert plain_modified is False
    assert whole_modified is False
    assert plain_result["input"][1] == plain_output
    assert whole_result["input"][1] == whole_output
