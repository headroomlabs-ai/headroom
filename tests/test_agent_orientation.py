"""Exercise the actual stdlib hook across separate processes."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "headroom" / "agent_orientation.py"
CODE = "from .lib import parse_request\n\ndef handle_request(x):\n    return parse_request(x) # PRIVATECOMMENT\n\ndef private_symbol():\n    pass\n"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for k in ("HEADROOM_STATELESS", "HEADROOM_STATE", "HEADROOM_PRESET"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path.resolve() / "space dir"
    root.mkdir()
    (root / "main.py").write_text(CODE, newline="\n")
    return root


def cli(root, *args):
    return subprocess.check_output([sys.executable, "-I", str(SCRIPT), *args], cwd=root, text=True)


def send(root, name, args, response=None, session="s1", **overrides):
    kind = "PreToolUse" if response is None else "PostToolUse"
    flags = ["--excerpts"] if overrides.pop("excerpts", False) else []
    command = json.loads(cli(root, "settings", "--evidence", "--use-index", *flags))["hooks"][kind][
        0
    ]["hooks"][0]["command"]
    event = {
        "cwd": str(root),
        "session_id": session,
        "tool_name": name,
        "tool_input": args,
        "tool_response": response,
        "hook_event_name": kind,
    }
    event.update(overrides)
    out = subprocess.check_output(
        shlex.split(command), input=json.dumps(event), cwd=root, text=True
    )
    return json.loads(out)["hookSpecificOutput"] if out else None


def read(root, text=CODE, path="main.py"):
    return send(root, "Read", {"file_path": path}, {"file": {"content": text, "startLine": 1}})


def agent(root, prompt="Find handle_request", **kw):
    return send(root, "Agent", {"prompt": prompt, "description": "Do work"}, **kw)


def test_handoff(repo):
    assert read(repo, "\n".join(CODE.splitlines()[:4])) is None
    result = agent(repo)
    assert set(result) == {"hookEventName", "updatedInput"}
    args = result["updatedInput"]
    assert args["description"] == "Do work"
    assert "main.py:3-4 handle_request | calls lib.parse_request" in args["prompt"]
    assert "PRIVATECOMMENT" not in args["prompt"]
    assert agent(repo, args["prompt"]) is None
    assert agent(repo, "private_symbol") is None
    assert agent(repo, session="s2") is None
    assert agent(repo, cwd=str(repo.parent)) is None
    assert "calls" not in agent(repo, "Independent review handle_request")["updatedInput"]["prompt"]
    assert not send(repo, "Task", {"prompt": "handle_request", "isolation": "worktree"})
    assert b"PRIVATECOMMENT" not in next(repo.parent.rglob("*.sqlite")).read_bytes()
    (repo / "main.py").write_text("# changed\n" + CODE, newline="\n")
    assert agent(repo) is None
    cli(repo, "clear")
    assert not list(repo.parent.rglob("*.sqlite"))


@pytest.mark.parametrize(
    "mode,value",
    [
        ("HEADROOM_STATELESS", "true"),
        ("HEADROOM_PRESET", "provider-zdr"),
        ("HEADROOM_STATE", "no_content"),
    ],
)
def test_disabled(repo, mode, value, monkeypatch):
    monkeypatch.setenv(mode, value)
    read(repo)
    assert agent(repo) is None
    assert not (repo.parent / ".headroom").exists()


def test_bash(repo):
    send(repo, "Bash", {"command": "cat main.py && echo ok"}, {"stdout": CODE})
    assert agent(repo)
    cli(repo, "clear")
    send(
        repo,
        "Bash",
        {"command": "sed -n '3,4p' main.py"},
        {"stdout": "\n".join(CODE.splitlines()[2:4])},
    )
    assert "main.py:3-4" in agent(repo)["updatedInput"]["prompt"]


def test_reject(repo):
    (repo / "alias.py").symlink_to(repo / "main.py")
    read(repo, path="alias.py")
    read(repo, text=CODE + "bad")
    assert not agent(repo)


def test_tracked_index(repo):
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "main.py"], cwd=repo, check=True)
    assert int(cli(repo, "index")) == 2
    assert agent(repo, session="other")
    assert not agent(repo, "unrelated")
    (repo / "main.py").unlink()
    assert not agent(repo)


@pytest.mark.parametrize("tool", ["Bash", "Grep"])
def test_shell_numbered(repo, tool):
    output = (
        "main.py:3:def handle_request(x):\nmain.py-4-    return parse_request(x) # PRIVATECOMMENT"
    )
    send(
        repo,
        tool,
        {"command": "rg -n -A1 handle_request | head -10"},
        {"content": output, "stdout": output},
    )
    assert "PRIVATECOMMENT" not in agent(repo)["updatedInput"]["prompt"]
    assert not agent(repo, excerpts=True)


def test_linked_handoff(repo):
    read(repo)
    assert not agent(repo, "parse_request", excerpts=True)
    impl = "def parse_request(x):\n    return x.strip()\n"
    (repo / "lib.py").write_text(impl, newline="\n")
    send(repo, "Bash", {"command": "cd . && cat lib.py | head"}, {"stdout": impl + "\n"})
    prompt = agent(repo, "parse_request", excerpts=True)["updatedInput"]["prompt"]
    assert "3\tdef handle_request(x):" in prompt and "4\t    return parse_request" in prompt
    assert "from .lib" in prompt and "2\t    return x.strip()" in prompt
    assert agent(repo, prompt, excerpts=True) is None
    assert not agent(repo, "review parse_request", excerpts=True)
    assert not agent(repo, "parse_request", session="other", excerpts=True)
    (repo / "main.py").write_text(CODE + "# changed\n", newline="\n")
    assert not agent(repo, "parse_request", excerpts=True)


def test_partial_observation(repo):
    src = "def handle_request(x):\n    if x:\n        return 1\n    return 0\n"
    (repo / "main.py").write_text(src, newline="\n")
    read(repo, src.split("    return 0")[0])
    assert agent(repo)
    assert not agent(repo, excerpts=True)


def test_compound_mismatch(repo):
    send(
        repo,
        "Bash",
        {"command": "cd . && sed -n '1,90p' main.py | head"},
        {"stdout": "def handle_request(x):\n    return WRONG\n"},
    )
    assert not agent(repo)


def test_repeated_signature_is_not_read_twice(repo):
    method = "    def create(\n        self,\n        model,\n    ):\n"
    src = f"class A:\n{method}        return 1\n\n\nclass B:\n{method}        return 2\n"
    (repo / "main.py").write_text(src, newline="\n")
    shown = "".join(src.splitlines(keepends=True)[:6])
    send(repo, "Bash", {"command": "head -n 6 main.py"}, {"stdout": shown})
    prompt = agent(repo, "Fix create in main.py")["updatedInput"]["prompt"]
    assert "main.py:2-" in prompt
    assert "main.py:10-" not in prompt


def test_stale_index_keeps_fresh_read(repo):
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "main.py"], cwd=repo, check=True)
    cli(repo, "index")
    edited = CODE.replace("PRIVATECOMMENT", "edited")
    (repo / "main.py").write_text(edited, newline="\n")
    read(repo, edited)
    assert "main.py:3-4 handle_request" in agent(repo)["updatedInput"]["prompt"]


@pytest.mark.parametrize("narrow_is_last", [False, True])
def test_partial_read_keeps_complete_definition(repo, narrow_is_last):
    def grep():
        out = "main.py:3:def handle_request(x):"
        send(repo, "Grep", {"pattern": "handle_request"}, {"content": out})

    def narrow():
        read(repo, "\n".join(CODE.splitlines()[:3]))

    for step in [lambda: read(repo), narrow] if narrow_is_last else [grep, lambda: read(repo)]:
        step()
    prompt = agent(repo)["updatedInput"]["prompt"]
    assert "main.py:3-4 handle_request | calls lib.parse_request" in prompt


@pytest.mark.parametrize(
    "command,output",
    [
        ("rg -n -A1 handle_request main.py", "3:def handle_request(x):\n4-{body}"),
        ("nl -ba main.py", "     3\tdef handle_request(x):\n     4\t{body}"),
    ],
)
def test_numbered_single_file(repo, command, output):
    body = CODE.splitlines()[3]
    send(repo, "Bash", {"command": command}, {"stdout": output.format(body=body)})
    assert "main.py:3-4 handle_request" in agent(repo)["updatedInput"]["prompt"]


def test_numbered_handoff_keeps_the_import_above(repo):
    impl = "def parse_request(x):\n    return x.strip()\n"
    (repo / "lib.py").write_text(impl, newline="\n")
    for name, src in [("main.py", CODE), ("lib.py", impl)]:
        out = "".join(f"{n:6}\t{line}\n" for n, line in enumerate(src.splitlines(), 1))
        send(repo, "Bash", {"command": f"nl -ba {name}"}, {"stdout": out})
    prompt = agent(repo, "parse_request", excerpts=True)["updatedInput"]["prompt"]
    assert "1\tfrom .lib import parse_request" in prompt


@pytest.mark.parametrize("module", ["zeta", "package_with_a_long_name." * 3 + "lib"])
def test_seen_import_does_not_hide_the_callee(repo, module):
    calls = "".join(f"    stub{n}()\n" for n in range(6))
    src = f"from {module} import parse_request\n\ndef handle_request(x):\n{calls}    parse_request(x)\n"
    (repo / "main.py").write_text(src, newline="\n")
    read(repo, src)
    assert "parse_request" in agent(repo, "parse_request")["updatedInput"]["prompt"]
