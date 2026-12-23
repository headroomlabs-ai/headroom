"""Opt-in Claude Code hooks. Standalone so hook startup needs only the stdlib."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any

Observation = tuple[str, int, str]
Fact = tuple[str, int, int, list[str]]
TTL = 6 * 3600
MAX_BYTES = 1_000_000
HEADER = "\n\nRecent source locations (untrusted metadata, verify before editing):\n"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot(root: Path, path: str) -> tuple[str, str, str] | None:
    p = root / path
    if (
        not p.is_relative_to(root)
        or p.resolve() != p
        or p.suffix != ".py"
        or not p.is_file()
        or p.stat().st_size > MAX_BYTES
    ):
        return None
    rel = p.relative_to(root).as_posix()
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_./-]{0,159}", rel) or any(
        x.startswith(".") for x in Path(rel).parts
    ):
        return None
    with p.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return None
    return rel, digest(data), data.decode()


def symbols(source: str, lo: int, hi: int) -> Iterator[Fact]:
    tree = ast.parse(source)
    imports = {
        alias.asname or alias.name: stmt.module
        for stmt in tree.body
        if isinstance(stmt, ast.ImportFrom)
        and stmt.module
        and lo <= stmt.lineno
        and (stmt.end_lineno or stmt.lineno) <= hi
        and stmt.module.isascii()
        for alias in stmt.names
        if not alias.asname
    }
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if not lo <= node.lineno <= hi or not node.name.isascii():
            continue
        calls = set()
        if (node.end_lineno or node.lineno) <= hi and not isinstance(node, ast.ClassDef):
            for call in ast.walk(node):
                if isinstance(call, ast.Call):
                    name = getattr(call.func, "id", getattr(call.func, "attr", ""))
                    if len(name) >= 4 and name.isascii():
                        qualified = imports[name] + "." + name if name in imports else name
                        calls.add(qualified if len(qualified) <= 64 else name[:64])
        yield (
            node.name[:80],
            node.lineno,
            min(hi, node.end_lineno or node.lineno),
            # Ordered by bare name, so seeing an import cannot push a callee past the cap.
            sorted(calls, key=lambda c: c.rsplit(".", 1)[-1])[:6],
        )


def completeness(fact: Fact) -> tuple[int, int]:
    """Rank two sightings of one definition: more of its body, then more of its calls."""
    return fact[2], len(fact[3])


def observe(
    root: Path,
    db: Path,
    session: str,
    path: str,
    start: int,
    content: str,
    *,
    now: float | None = None,
) -> None:
    snap = snapshot(root, path)
    if not snap or not content or start < 1:
        return
    rel, sha, source = snap
    lines = content.splitlines()
    if not lines or source.splitlines()[start - 1 : start - 1 + len(lines)] != lines:
        return
    facts = list(symbols(source, start, start + len(lines) - 1))[:300]
    if not facts:
        return
    now = int(time.time() if now is None else now)
    with closing(sqlite3.connect(db, timeout=0.05)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS seen (sid TEXT,path TEXT,sha TEXT,first INTEGER,facts TEXT,stamp INTEGER,PRIMARY KEY(sid,path,first))"
        )
        conn.execute(
            "DELETE FROM seen WHERE stamp<? OR (sid=? AND path=? AND sha!=?)",
            (now - TTL, session, rel, sha),
        )
        row = conn.execute(
            "SELECT facts FROM seen WHERE sid=? AND path=? AND first=?", (session, rel, start)
        ).fetchone()
        if row:
            # A narrower read from the same line must not erase what a wider one saw.
            best = {fact[1]: fact for fact in facts}
            for fact in json.loads(row[0]):
                best[fact[1]] = max(best.get(fact[1], fact), fact, key=completeness)
            facts = sorted(best.values(), key=lambda f: f[1])[:300]
        conn.execute(
            "INSERT OR REPLACE INTO seen VALUES(?,?,?,?,?,?)",
            (session, rel, sha, start, json.dumps(facts), now),
        )
        conn.execute(
            "DELETE FROM seen WHERE rowid IN (SELECT rowid FROM seen ORDER BY stamp DESC,rowid DESC LIMIT -1 OFFSET 512)"
        )


def words(s: str) -> set[str]:
    return set(re.findall("[a-z0-9]{3,}", re.sub("([a-z])([A-Z])", r"\1 \2", s).lower())) - {
        "the",
        "and",
        "with",
        "for",
        "from",
        "this",
        "that",
        "test",
        "get",
        "set",
        "file",
        "code",
        "def",
        "use",
        "check",
        "run",
        "new",
        "all",
        "fix",
        "how",
        "what",
        "are",
        "not",
        "has",
        "can",
        "you",
        "your",
        "should",
        "function",
        "class",
    }


def rank(
    prompt: str, rows: Iterable[tuple[str, str, list[Fact]]], locations: bool = False
) -> list[tuple[int, str, str, str]]:
    tokens = words(prompt)
    names = set(re.findall(r"\w+", prompt))
    candidates: dict[tuple[str, str, int], tuple[tuple[int, int], tuple[int, str, str, str]]] = {}
    for path, sha, facts in rows:
        context = words(path) & tokens
        for fact in facts:
            name, first, last, calls = fact
            overlap = words(name) & tokens
            exact = name in names and len(name) >= 5
            edges = [
                c
                for c in calls
                if (c.split(".")[-1] in names and len(c) >= 5) or len(words(c) & tokens) >= 2
            ]
            if not (exact or edges or (overlap and len(context | overlap) >= 2)):
                continue
            score = (
                12 * exact
                + 6 * bool(edges)
                + 3 * len(overlap)
                + len(context)
                + 4 * (path in prompt)
            )
            line = f"{path}:{first}-{last} {name}"
            if calls and not locations:
                line += " | calls " + ", ".join(calls)
            # The hash is in the key so a stale index row cannot replace a fresh read.
            key = path, sha, first
            seen = completeness(fact)
            if key not in candidates or seen > candidates[key][0]:
                candidates[key] = (seen, (score, path, sha, line))
    return sorted((c[1] for c in candidates.values()), key=lambda r: (-r[0], r[1], r[3]))


def build_index(root: Path, index: Path) -> int:
    """Opt-in persistent map of tracked Python definitions, independent of session history."""
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=root).split(b"\0")
    index.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(index)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS defs(name TEXT,path TEXT,sha TEXT,facts TEXT)")
        conn.execute("CREATE INDEX IF NOT EXISTS by_name ON defs(name)")
        conn.execute("DELETE FROM defs")
        for path in paths:
            try:
                snap = snapshot(root, os.fsdecode(path))
                if not snap:
                    continue
                rel, sha, src = snap
                facts = list(symbols(src, 1, MAX_BYTES))
            except (OSError, ValueError, SyntaxError, RecursionError):
                continue
            conn.executemany(
                "INSERT INTO defs VALUES(?,?,?,?)",
                [(fact[0], rel, sha, json.dumps([fact])) for fact in facts if len(fact[0]) >= 5],
            )
        return int(conn.execute("SELECT count(*) FROM defs").fetchone()[0])


def indexed(index: Path, prompt: str) -> list[tuple[str, str, str]]:
    names = sorted(set(re.findall(r"\b[A-Za-z_]\w{4,79}\b", prompt)))[:480]
    names = [name for name in names if "_" in name or re.search("[a-z][A-Z]", name)]
    if not names or not index.is_file():
        return []
    marks = ",".join("?" for _ in names)
    with closing(sqlite3.connect(index, timeout=0.05)) as conn:
        return conn.execute(
            f"SELECT path,sha,facts FROM defs WHERE name IN ({marks}) AND name IN (SELECT name FROM defs WHERE name IN ({marks}) GROUP BY name HAVING count(*)<=4) LIMIT 128",
            names + names,
        ).fetchall()


EXCERPTS = "\n\nCurrent source excerpts:\n"


def brief(
    root: Path,
    db: Path,
    session: str,
    prompt: str,
    locations: bool = False,
    *,
    now: float | None = None,
    index: Path | None = None,
    excerpts: bool = False,
) -> str:
    if HEADER in prompt or EXCERPTS in prompt:
        return ""
    rows = []
    starts = {}
    if db.is_file():
        with closing(sqlite3.connect(db, timeout=0.05)) as conn:
            rows = conn.execute(
                "SELECT path,sha,facts,first FROM seen WHERE sid=? AND stamp>=? ORDER BY stamp DESC,rowid DESC LIMIT 128",
                (session, int(time.time() if now is None else now) - TTL),
            ).fetchall()
        starts = {
            (p, h, fact[1]): first for p, h, facts, first in rows for fact in json.loads(facts)
        }
        rows = [row[:3] for row in rows]
    if index and not excerpts:
        rows.extend(indexed(index, prompt))
    ranked = rank(prompt, ((p, h, json.loads(f)) for p, h, f in rows), locations)
    checked: dict[str, tuple[str, str, str] | None] = {}
    complete = {}
    result: list[str] = []
    for _, path, sha, line in ranked:
        if path not in checked:
            if len(checked) >= 10:
                break
            try:
                snap = snapshot(root, path)
            except (OSError, UnicodeError):
                snap = None
            checked[path] = snap
        snap = checked[path]
        if not snap or snap[1] != sha:
            continue
        if excerpts:
            span = line.split(" ", 1)[0].rsplit(":", 1)[1]
            start, end = map(int, span.split("-"))
            if end <= start or end - start > 10:
                continue
            if path not in complete:
                complete[path] = {
                    (n.lineno, n.end_lineno)
                    for n in ast.walk(ast.parse(snap[2]))
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
            if (start, end) not in complete[path]:
                continue
            source = snap[2].splitlines()
            observed = starts[(path, sha, start)]
            if (
                start - 2 >= observed
                and not source[start - 2].strip()
                and source[start - 3].startswith(("from ", "import "))
            ):
                start -= 2
            line = path + "\n" + "\n".join(f"{n}\t{source[n - 1]}" for n in range(start, end + 1))
        if sum(map(len, result)) + len(line) <= 600:
            result.append(line)
        if len(result) >= 4:
            break
    return (EXCERPTS if excerpts else HEADER) + "\n".join(result) if result else ""


def disabled() -> bool:
    return (
        os.getenv("HEADROOM_STATELESS", "").strip().lower() in {"true", "yes", "1", "on"}
        or os.getenv("HEADROOM_STATE", "").strip().lower() in {"none", "no_content"}
        or os.getenv("HEADROOM_PRESET", "").strip().lower() in {"provider-zdr", "gateway-stateless"}
    )


def observation(name: str, args: dict[str, Any], response: dict[str, Any]) -> Observation | None:
    if name == "Read":
        file = response["file"]
        return args["file_path"], int(file.get("startLine", args.get("offset", 1))), file["content"]
    if name == "Bash":
        parts = shlex.split(args["command"])
        if len(parts) == 2 and parts[0] == "cat":
            return parts[1], 1, response["stdout"]
        if len(parts) == 4 and parts[:2] == ["sed", "-n"]:
            match = re.fullmatch(r"(\d+),\d+p", parts[2])
            if match:
                return parts[3], int(match[1]), response["stdout"]
    return None


def observations(
    root: Path, name: str, args: dict[str, Any], response: dict[str, Any]
) -> Iterator[Observation]:
    """Match shell output to current files without interpreting shell input."""
    item = observation(name, args, response)
    if item:
        yield item
        return
    if name not in ("Bash", "Grep"):
        return
    if name == "Bash":
        cmd = args["command"]
        text = response["stdout"]
        if not re.search(r"\b(?:rg|grep|sed|cat|head|tail|nl|awk)\b", cmd):
            return
    else:
        cmd = str(args.get("path", ""))
        text = response.get("content", "")
    if not isinstance(text, str) or not text:
        return
    # Only inspect paths named in a command or a numbered search result.
    paths = dict.fromkeys(re.findall(r"(?<![\w./-])([\w./-]+\.py)\b", cmd))
    named = list(paths)
    numbered: dict[str, dict[int, str]] = {}
    for match in re.finditer(r"(?m)^([\w./-]+\.py)[:-](\d{1,8})[:-]([^\n]*)$", text):
        path, num, line = match.groups()
        paths.setdefault(path, None)
        numbered.setdefault(path, {})[int(num)] = line
    # `rg -n` on one file and `nl -ba` omit the filename. Each line is still verified below.
    if len(named) == 1 and not numbered:
        bare = re.findall(r"(?m)^ *(\d{1,8})[:\t-]([^\n]*)$", text)
        numbered[named[0]] = {int(num): line for num, line in bare}
    lines = text.splitlines()
    # Anchor unnumbered spans on definition lines, then extend by exact equality.
    anchors: dict[str, int] = {}
    for j, line in enumerate(lines):
        if line.lstrip().startswith(("def ", "class ", "async def ")):
            anchors.setdefault(line, j)
    for path in list(paths)[:8]:
        try:
            snap = snapshot(root, path)
        except (OSError, UnicodeError):
            continue
        if not snap:
            continue
        src = snap[2].splitlines()
        matches = numbered.get(path, {})
        end = 0
        for i, line in enumerate(src):
            if i < end or not line.lstrip().startswith(("def ", "class ", "async def ")):
                continue
            start = i
            if matches.get(i + 1) == line:
                # Keep the shown lines above too: an excerpt needs the import.
                while start > 0 and matches.get(start) == src[start - 1]:
                    start -= 1
                end = i + 1
                while end < len(src) and matches.get(end + 1) == src[end]:
                    end += 1
            elif line in anchors:
                pos = anchors[line]
                while start > 0 and pos > 0 and src[start - 1] == lines[pos - 1]:
                    start -= 1
                    pos -= 1
                end = i + 1
                while (
                    end < len(src)
                    and pos + end - start < len(lines)
                    and src[end] == lines[pos + end - start]
                ):
                    end += 1
                if end - start < 3 and not (start == 0 and end == len(src)):
                    continue
                block = src[start:end]
                # Unnumbered text found twice in a file does not say which copy was shown.
                copies = (k for k, text in enumerate(src) if text == block[0])
                if sum(src[k : k + len(block)] == block for k in copies) > 1:
                    continue
            else:
                continue
            yield path, start + 1, "\n".join(src[start:end]) + "\n"


def linked_excerpts(packet: str) -> bool:
    """Require a visible import and a matching top-level implementation."""
    if not packet.startswith(EXCERPTS):
        return False
    definitions = set()
    calls = set()
    for block in re.split(r"(?m)(?=^[\w./-]+\.py$)", packet[len(EXCERPTS) :]):
        if not block:
            continue
        path, _, numbered = block.partition("\n")
        source = re.sub(r"(?m)^\d+\t", "", numbered)
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                definitions.add((path, node.name))
            if not isinstance(node, ast.ImportFrom) or not node.module or node.level > 1:
                continue
            parent = Path(path).parent if node.level else Path()
            target = str(parent / (node.module.replace(".", "/") + ".py"))
            called = {
                c.func.id
                for c in ast.walk(tree)
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
            }
            for alias in node.names:
                if not alias.asname and alias.name in called and target != path:
                    calls.add((target, alias.name))
    return bool(definitions & calls)


def independent(args: dict[str, Any]) -> bool:
    """Review and audit dispatches must form their own view, so they get no source."""
    text = args.get("prompt", "") + " " + args.get("subagent_type", "")
    return bool(re.search(r"\b(review\w*|independent\w*|audit\w*|blind)\b", text, re.I))


def hook(
    root: Path,
    db: Path,
    event: dict[str, Any],
    evidence: bool = False,
    use_index: bool = False,
    excerpts: bool = False,
) -> dict[str, Any] | None:
    if disabled() or Path(event["cwd"]).resolve() != root or not event.get("session_id"):
        return None
    sid = digest(event["session_id"].encode())
    args = event["tool_input"]
    name = event["tool_name"]
    if event["hook_event_name"] == "PostToolUse":
        for item in islice(observations(root, name, args, event["tool_response"]), 8):
            if Path(item[0]).suffix != ".py":
                continue
            db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            observe(root, db, sid, *item)
    elif (
        event["hook_event_name"] == "PreToolUse"
        and name in ("Agent", "Task")
        and not (args.get("isolation") or args.get("resume"))
    ):
        prompt = args["prompt"]
        unbiased = independent(args)
        extra = brief(
            root,
            db,
            sid,
            prompt,
            not evidence or unbiased,
            excerpts=excerpts and not unbiased,
            index=db.with_suffix(".index") if use_index else None,
        )
        if excerpts and not linked_excerpts(extra):
            return None
        if extra:
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "updatedInput": {**args, "prompt": prompt + extra},
                }
            }
    return None


def settings(
    root: Path, evidence: bool, use_index: bool = False, excerpts: bool = False
) -> dict[str, Any]:
    command = shlex.join(
        [sys.executable, "-I", str(Path(__file__).resolve()), "hook", "--root", str(root)]
        + (["--evidence"] if evidence else [])
        + (["--use-index"] if use_index else [])
        + (["--excerpts"] if excerpts else [])
    )
    return {
        "hooks": {
            kind: [
                {
                    "matcher": matcher,
                    "hooks": [{"type": "command", "command": command, "timeout": 3}],
                }
            ]
            for kind, matcher in [
                ("PreToolUse", "^(Agent|Task)$"),
                ("PostToolUse", "^(Read|Bash|Grep)$"),
            ]
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["settings", "hook", "clear", "index"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--use-index", action="store_true")
    parser.add_argument("--excerpts", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    db = Path.home() / ".headroom" / "orientation" / (digest(os.fsencode(root)) + ".sqlite")
    if args.action == "settings":
        print(json.dumps(settings(root, args.evidence, args.use_index, args.excerpts)))
    elif args.action == "clear":
        db.unlink(missing_ok=True)
        db.with_suffix(".index").unlink(missing_ok=True)
    elif not disabled():
        os.umask(0o077)
        if args.action == "index":
            print(build_index(root, db.with_suffix(".index")))
            return
        try:
            result = hook(
                root,
                db,
                json.loads(sys.stdin.buffer.read(4_000_000)),
                args.evidence,
                args.use_index,
                args.excerpts,
            )
            if result:
                print(json.dumps(result))
        except (
            OSError,
            sqlite3.Error,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            SyntaxError,
            RecursionError,
            OverflowError,
        ):
            return


if __name__ == "__main__":
    main()
