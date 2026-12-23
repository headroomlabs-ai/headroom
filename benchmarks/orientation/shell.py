"""Synthetic code navigation, local allowlisted shell emulator, no model commands executed."""

import ast
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

import httpx
from run import ao, tool

MODELS = [
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-6-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
]
# (package, function, signature, implementation, desired expression, assignment)
TASKS = [
    (
        "billing",
        "invoice_due",
        "subtotal, credit",
        "max(0, subtotal + credit)",
        "max(0, subtotal - credit)",
        "Fix invoice_due. Applied credit must decrease the balance without making it negative.",
    ),
    (
        "queue",
        "retry_delay",
        "base, attempts, cap",
        "max(cap, base * 2 ** attempts)",
        "min(cap, base * 2 ** attempts)",
        "Retry delay must use the cap as an upper bound, keeping exponential backoff.",
    ),
    (
        "search",
        "page_offset",
        "page, size",
        "page * size",
        "(page - 1) * size",
        "Correct page_offset for one-based pages. Page one starts at zero.",
    ),
    (
        "storage",
        "is_expired",
        "now, expires_at",
        "now > expires_at",
        "now >= expires_at",
        "In storage expiration must be inclusive at the boundary.",
    ),
    (
        "routing",
        "select_region",
        "preferred, fallback",
        "fallback or preferred",
        "preferred or fallback",
        "Fix select_region to prefer the explicit region and then use fallback.",
    ),
    (
        "batch",
        "batch_count",
        "total, size",
        "total // size",
        "(total + size - 1) // size",
        "Use integer ceiling division in batch_count for positive sizes, using the total + size - 1 formula.",
    ),
]


def fixture():
    files = {}
    gold = []
    for i, (pkg, sym, args, bad, good, _) in enumerate(TASKS):
        module = ["ledger", "timers", "windows", "lifetime", "preferences", "chunks"][i]
        for j, name in enumerate([module, "legacy", "preview", "entry"]):
            rows = [
                f"def {pkg}_{name}_setting_{k}(value):\n    if value is None:\n        return {k}\n    return max({k}, value)\n"
                for k in range(45)
            ]
            target = f"def {sym}({args}):\n    return {bad}\n"
            if name == "entry":
                target = f"from .{module} import {sym}\n\ndef process_{pkg}({args}):\n    return {sym}({args})\n"
            rows.insert(7 + (i * 9 + j * 4) % 34, target)
            path = pkg + "/" + name + ".py"
            files[path] = "\n".join(rows)
            if name == module:
                gold.append((path, files[path].replace("return " + bad, "return " + good)))
    return files, gold


def paths(files, requested):
    return {
        p: c
        for p, c in files.items()
        if not requested
        or any(
            x in (".", "./", "*")
            or p == x.removeprefix("./")
            or p.startswith(x.removeprefix("./").rstrip("/") + "/")
            for x in requested
        )
    }


def glob_match(path, glob):
    """rg's glob syntax: "*" stays inside one directory, "**" crosses them, "{a,b}" alternates."""
    if "/" not in glob:
        path = PurePosixPath(path).name
    pattern, depth = "", 0
    for token in re.findall(r"\*\*/|\*\*|\[!?\]?[^\]]*\]|.", glob.lstrip("/")):
        if token == "{":
            depth += 1
            pattern += "(?:"
        elif token == "}" and depth:
            depth -= 1
            pattern += ")"
        elif token == "," and depth:
            pattern += "|"
        elif token.startswith("[") and len(token) > 1:
            pattern += token.replace("[!", "[^", 1)
        else:
            wildcards = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
            pattern += wildcards.get(token, re.escape(token))
    try:
        return bool(re.fullmatch(pattern, path))
    except re.error as error:
        raise ValueError(f"unsupported glob {glob!r}") from error


def verdict(path, globs, is_dir):
    """The last rg -g glob matching this entry: True to search, False if "!", else None."""
    keep = None
    for g in globs:
        body = g.removeprefix("!")
        if body.endswith("/") and not is_dir:
            continue
        if glob_match(path, body.rstrip("/")):
            keep = not g.startswith("!")
    return keep


def selected(path, globs, roots):
    """rg -g: an excluded directory is not entered, except one named on the command line."""
    parts = path.split("/")
    depth = max((len(r.split("/")) for r in roots if path.startswith(r + "/")), default=0)
    if any(
        verdict("/".join(parts[:i]), globs, True) is False for i in range(depth + 1, len(parts))
    ):
        return False
    keep = verdict(path, globs, False)
    return all(g.startswith("!") for g in globs) if keep is None else keep


def found(files, requested):
    return all(paths(files, [x]) for x in requested if not x.startswith("-"))


def stage(args, files, pipe):
    """Run one command; return its output and whether Bash would report success."""
    op, *rest = args
    if op == "pwd":
        return "/repo", True
    if op == "cd" and rest == ["/repo"]:
        return "", True
    if op == "ls":
        return "\n".join(paths(files, rest)), found(files, rest)
    if op in ("head", "tail"):
        n = (
            int(rest.pop(0).lstrip("-"))
            if rest and rest[0] != "-n" and rest[0].startswith("-")
            else 10
        )
        if rest[:1] == ["-n"]:
            n = int(rest[1])
            rest = rest[2:]
        lines = (pipe if pipe is not None else "\n".join(paths(files, rest).values())).splitlines()
        ok = pipe is not None or found(files, rest)
        return "\n".join(lines[:n] if op == "head" else lines[-n:]), ok
    if op == "cat":
        return "\n".join(paths(files, rest).values()), found(files, rest)
    if op == "sed" and rest[0] == "-n":
        lo, hi = map(int, re.fullmatch(r"(\d+),(\d+)p", rest[1]).groups())
        text = pipe if pipe is not None else "\n".join(paths(files, rest[2:]).values())
        ok = pipe is not None or found(files, rest[2:])
        return "\n".join(text.splitlines()[lo - 1 : hi]), ok
    if op not in ("rg", "grep"):
        raise ValueError
    flags = ["-n"]
    pat = None
    scope = []
    globs = []
    files_only = False
    while rest:
        a = rest.pop(0)
        if a == "--files":
            files_only = True
            continue
        flag, eq, value = a.partition("=")
        if flag in ("-g", "--glob", "--include"):
            if (flag == "--include") != (op == "grep"):
                raise ValueError
            globs.append(value if eq else rest.pop(0))
            continue
        if a in ("-t", "--type"):
            if rest.pop(0) != "py":  # every fixture file is Python
                raise ValueError
            continue
        if a in ("--", "-e", "--line-number", "--hidden"):
            continue
        if a in ("-A", "-B", "-C"):
            flags.append(a + str(min(30, int(rest.pop(0)))))
            continue
        if re.fullmatch("-[ABC][0-9]{1,2}", a):
            flags.append(a)
            continue
        if a.startswith("-"):
            if not re.fullmatch("-[nrilwEFHRh]+", a):
                raise ValueError
            flags += ["-" + x for x in a if x in "ilwF"]
            continue
        if pat is None:
            pat = a
        else:
            scope.append(a)
    if files_only:
        scope = ([pat] if pat else []) + scope
    if op == "grep":  # --include is a plain fnmatch of the basename: braces are literal
        searched = {
            p: c
            for p, c in paths(files, scope).items()
            if not globs or any(fnmatchcase(PurePosixPath(p).name, g) for g in globs)
        }
    else:  # rg searches a file named outright whatever the globs say
        roots = [x.removeprefix("./").rstrip("/") for x in scope]
        searched = {
            p: c for p, c in paths(files, scope).items() if p in roots or selected(p, globs, roots)
        }
    if files_only:
        return "\n".join(searched), bool(searched)
    if not pat or len(pat) > 256:
        raise ValueError
    out = []
    for p, c in ({"": pipe} if pipe is not None else searched).items():
        r = subprocess.run(
            ["rg", "--no-config", *flags, "-e", pat, "-"],
            input=c,
            capture_output=True,
            text=True,
            timeout=1,
        )
        if r.returncode == 2:
            raise ValueError
        if "-l" in flags and r.stdout:
            out.append(p)
        else:
            out.extend((p + ":" if p else "") + s for s in r.stdout.splitlines())
    return "\n".join(out), bool(out)


def shell(cmd, files):
    cmd = cmd.replace("\n", ";") if "--bash-only" in sys.argv else cmd
    lexer = shlex.shlex(cmd, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        output = []
        part = []
        pipe = None
        ok, skip = True, False
        for token in list(lexer) + [";"]:
            if token not in ("&&", ";", "|"):
                part.append(token)
                continue
            if not part:
                continue
            if not skip:
                pipe, ok = stage(part, files, pipe)
            part = []
            if token == "|":
                continue
            if not skip:
                output.append(pipe)
            pipe = None
            skip = token == "&&" and (skip or not ok)
        return "\n".join(output)[:10000] or "No matches"
    except (AttributeError, IndexError, TypeError, ValueError, subprocess.TimeoutExpired):
        return "Unsupported syntax. Use simple rg, grep, sed -n, cat, head, tail or ls."


TOOLS = [
    tool(
        "Bash",
        "Local /repo shell subset. Supports rg, grep, sed -n, cat, head, tail, ls, pipes and &&. Use relative paths.",
        command="string",
    ),
    tool("Grep", "Search regular expression across repository.", pattern="string"),
    tool(
        "Read",
        "Read numbered file, optional offset and limit.",
        path="string",
        offset="integer",
        limit="integer",
    ),
    tool(
        "Edit",
        "Final answer. Replace unique literal substring. Ends task.",
        path="string",
        old_string="string",
        new_string="string",
    ),
]


def packet(root, db, task, files, arm):
    if arm == "base":
        return ""
    if arm in ("full", "caller", "decoy"):
        return ao.brief(root, db, ao.digest(b"bench"), task, excerpts=True)
    hint = ao.brief(root, db, "bench", task, False)
    if arm == "map":
        return hint
    return ao.brief(root, db, "bench", task, excerpts=True)


def trial(job):
    m, i, arm, root, db, files, gold = job
    claude = m.startswith("claude")
    task = TASKS[i][-1]
    hint = packet(root, db, task, files, arm)
    text = (
        "Fix the production implementation reached from entry.py. Leave legacy and preview intact. Make the minimal expression change. Finish via Edit.\n"
        + task
        + hint
    )
    messages = [{"role": "user", "content": text}]
    row = {
        "model": m,
        "case": i,
        "arm": arm,
        "hint": len(hint),
        "input": 0,
        "output": 0,
        "cached": 0,
        "reasoning": 0,
        "tools": [],
        "rounds": 0,
        "invalid": 0,
        "correct": False,
    }
    if claude:
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
    else:
        url = "https://api.openai.com/v1/responses"
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    with httpx.Client(headers=headers, timeout=75) as client:
        for _ in range(6):
            if claude:
                payload = {"model": m, "max_tokens": 1200, "messages": messages, "tools": TOOLS}
            else:
                payload = {
                    "model": m,
                    "max_output_tokens": 1200,
                    "store": False,
                    "include": ["reasoning.encrypted_content"],
                    "input": messages,
                    "tools": [
                        {
                            "type": "function",
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": t["input_schema"],
                            "strict": False,
                        }
                        for t in TOOLS
                    ],
                }
            for retry in range(3):
                r = client.post(url, json=payload)
                if r.status_code not in [429, 500, 502, 503, 529]:
                    break
                time.sleep(3**retry)
            if r.status_code != 200:
                raise ValueError(
                    (m, i, arm, r.status_code, r.json().get("error", {}).get("message", "")[:180])
                )
            data = r.json()
            u = data["usage"]
            row["rounds"] += 1
            row["output"] += u["output_tokens"]
            row["input"] += (
                u["input_tokens"]
                + u.get("cache_read_input_tokens", 0)
                + u.get("cache_creation_input_tokens", 0)
            )
            row["cached"] += u.get("cache_read_input_tokens", 0) + u.get(
                "input_tokens_details", {}
            ).get("cached_tokens", 0)
            row["reasoning"] += u.get("output_tokens_details", {}).get("reasoning_tokens", 0)
            if claude:
                messages.append({"role": "assistant", "content": data["content"]})
                calls = [
                    (x["name"], x["input"], x["id"])
                    for x in data["content"]
                    if x["type"] == "tool_use"
                ]
            else:
                calls = [
                    (x["name"], json.loads(x["arguments"]), x["call_id"])
                    for x in data["output"]
                    if x["type"] == "function_call"
                ]
                # Stateless requests must replay reasoning items along with the calls.
                messages.extend(data["output"])
            if "--audit" in sys.argv:
                blocks = data["content" if claude else "output"]
                prose = sum(
                    len(x.get("text", ""))
                    if claude
                    else sum(len(b.get("text", "")) for b in x.get("content", []))
                    for x in blocks
                    if x["type"] in ("text", "message")
                )
                args = sum(len(json.dumps(a, separators=(",", ":"))) for name, a, uid in calls)
                row.setdefault("usage", []).append(
                    {
                        "out": u["output_tokens"],
                        "prose_chars": prose,
                        "args_chars": args,
                        "calls": [name for name, a, uid in calls],
                        "blocks": [b["type"] for b in blocks],
                    }
                )
            if not calls:
                break
            replies = []
            for name, a, uid in calls:
                path = a.get("path", "").removeprefix("/repo/").removeprefix("./")
                src = files.get(path, "")
                row["tools"].append(name)
                if name == "Edit":
                    old = a.get("old_string", "")
                    if path == gold[i][0] and old and src.count(old) == 1:
                        try:
                            row["correct"] = ast.dump(
                                ast.parse(src.replace(old, a["new_string"]))
                            ) == ast.dump(ast.parse(gold[i][1]))
                        except (SyntaxError, ValueError, KeyError):
                            pass
                    return row
                if name == "Read":
                    off = a.get("offset") or 1
                    out = (
                        "\n".join(
                            f"{n}\t{line}"
                            for n, line in enumerate(src.splitlines(), 1)
                            if off <= n < off + (a.get("limit") or 2000)
                        )
                        or "No such file"
                    )
                else:
                    cmd = a["command"] if name == "Bash" else "rg " + shlex.quote(a["pattern"])
                    out = shell(cmd, files)
                    row["invalid"] += int(out.startswith("Unsupported"))
                    if name == "Bash":
                        row["tools"][-1] += ":" + ",".join(
                            re.findall(r"\b(?:rg|grep|sed|cat|head|tail|ls)\b", cmd)
                        )
                if claude:
                    replies.append({"type": "tool_result", "tool_use_id": uid, "content": out})
                else:
                    messages.append({"type": "function_call_output", "call_id": uid, "output": out})
            if claude:
                messages.append({"role": "user", "content": replies})
    return row


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        db = root / "db"
        files, gold = fixture()
        for path, src in files.items():
            (root / path).parent.mkdir(exist_ok=True)
            (root / path).write_text(src, newline="\n")
            ao.observe(root, db, "bench", path, 1, src)
        saved = set()
        if len(sys.argv) > 1:
            for line in Path(sys.argv[1]).read_text().splitlines():
                r = json.loads(line)
                saved.add((r["model"], r["case"], r["arm"]))
        jobs = [
            (m, i, a, root, db, files, gold)
            for i in range(6)
            for m in MODELS
            for a in ("base", "map", "snippet")
            if (m, i, a) not in saved
        ]
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            for f in concurrent.futures.as_completed([pool.submit(trial, j) for j in jobs]):
                try:
                    print(json.dumps(f.result()), flush=True)
                except Exception as e:
                    print(str(e)[:260], file=sys.stderr, flush=True)
