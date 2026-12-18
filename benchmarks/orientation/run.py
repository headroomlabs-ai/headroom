"""Paired Claude navigation benchmark. Only generated code crosses the network."""

import ast
import concurrent.futures
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "headroom"))
import agent_orientation as ao

CASES = [
    ("queue", "retry_delay", "backoff", "Retry delay must double the backoff."),
    (
        "billing",
        "invoice_total",
        "subtotal",
        "Fix invoice totals. The invoice_total function should double the subtotal.",
    ),
    (
        "store",
        "cache_lifetime",
        "ttl",
        "Cached objects expire early. cache_lifetime should double the ttl.",
    ),
    ("events", "batch_limit", "capacity", "The batch limit should be twice the capacity."),
    (
        "transport",
        "socket_timeout",
        "deadline",
        "Double the deadline for socket connections in transport.",
    ),
    (
        "search",
        "page_window",
        "size",
        "In search/policy.py change page_window to return twice the size.",
    ),
    ("audit", "retention_period", "days", "Audit logs need twice the retention period in days."),
    ("jobs", "lease_duration", "interval", "lease_duration should double the interval."),
]


def fixture():
    files = {}
    for area, symbol, var, _ in CASES:
        for name in ["policy", "preview", "legacy", "handler"]:
            rows = []
            for i in range(24):
                fn = f"{area}_{name}_option_{i}"
                rows.append(f"def {fn}(value):\n    return max(0, value + {i})\n")
            target = f"def {symbol}({var}):\n    return {var} * 1\n"
            if name == "handler":
                target = f"from .policy import {symbol}\n\ndef process_{area}({var}):\n    return {symbol}({var})\n"
            rows.insert(10, target)
            files[f"{area}/{name}.py"] = "\n".join(rows)
    return files


def tool(name, description, **fields):
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {k: {"type": v} for k, v in fields.items()},
            "required": [k for k in fields if k not in ("offset", "limit")],
        },
    }


TOOLS = [
    tool(
        "Grep",
        "Literal case insensitive substring across repo, returns path:line:text, first 40 hits.",
        pattern="string",
    ),
    tool(
        "Read",
        "Read file with 1-based line numbers, optional offset and limit.",
        path="string",
        offset="integer",
        limit="integer",
    ),
    tool(
        "Edit",
        "Final answer. Replace one unique literal substring. Ends task.",
        path="string",
        old_string="string",
        new_string="string",
    ),
]
LOOKUP = tool(
    "Lookup",
    "Search recent source observations for symbol locations and call relationships.",
    query="string",
)


def targeted(hint):
    if not hint:
        return ""
    return hint.replace(
        ao.HEADER,
        ao.HEADER
        + "Start with a narrow Read (offset=start, limit=end-start+1). Expand as needed.\n",
    )


def ranges(hint):
    def arguments(match):
        start, end = map(int, match.groups())
        return f" Read(offset={start}, limit={end - start + 1}) "

    return re.sub(r":(\d+)-(\d+) ", arguments, hint)


def trial(job):
    model, arm, i, root, db, files = job
    area, sym, var, task = CASES[i]
    path = area + "/policy.py"
    gold = files[path].replace(f"{var} * 1", f"{var} * 2")

    def hints(query):
        return ao.brief(root, db, "bench", query, arm == "locations")

    hint = hints(task) if arm in ("locations", "evidence") else ""
    if arm == "targeted":
        hint = targeted(ao.brief(root, db, "bench", task, True))
    if arm == "ranges":
        hint = ranges(ao.brief(root, db, "bench", task, True))
    messages = [
        {
            "role": "user",
            "content": "Fix the production code used by the process handler. Leave legacy and preview untouched. Change only the multiplier literal from 1 to 2. Finish with Edit.\n"
            + task
            + hint,
        }
    ]
    result = {
        "model": model,
        "arm": arm,
        "case": i,
        "input": 0,
        "output": 0,
        "cached": 0,
        "tools": [],
        "hint_chars": len(hint),
        "correct": False,
        "text_chars": 0,
        "arg_chars": 0,
        "bounded": 0,
        "other_blocks": 0,
        "rounds": 0,
    }
    start = time.monotonic()
    with httpx.Client(
        timeout=60,
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
    ) as client:
        for _turn in range(6):
            for retry in range(4):
                r = client.post(
                    "https://api.anthropic.com/v1/messages",
                    json={
                        "model": model,
                        "max_tokens": 800,
                        "messages": messages,
                        "tools": TOOLS + ([LOOKUP] if arm == "lookup" else []),
                    },
                )
                if r.status_code not in (429, 500, 502, 503, 529):
                    break
                time.sleep(2**retry)
            r.raise_for_status()
            data = r.json()
            u = data["usage"]
            result["input"] += (
                u["input_tokens"]
                + u.get("cache_creation_input_tokens", 0)
                + u.get("cache_read_input_tokens", 0)
            )
            result["cached"] += u.get("cache_read_input_tokens", 0)
            result["output"] += u["output_tokens"]
            messages.append({"role": "assistant", "content": data["content"]})
            result["rounds"] += 1
            replies = []
            for block in data["content"]:
                if block["type"] == "text":
                    result["text_chars"] += len(block["text"])
                elif block["type"] == "tool_use":
                    result["arg_chars"] += len(json.dumps(block["input"], separators=(",", ":")))
                    result["bounded"] += int("limit" in block["input"])
                else:
                    result["other_blocks"] += 1
                if block["type"] != "tool_use":
                    continue
                a = block["input"]
                name = block["name"]
                result["tools"].append(name)
                f = a.get("path", "").removeprefix("./")
                src = files.get(f, "")
                if name == "Edit":
                    old = a.get("old_string", "")
                    if f == path and old and src.count(old) == 1:
                        try:
                            result["correct"] = ast.dump(
                                ast.parse(src.replace(old, a["new_string"]))
                            ) == ast.dump(ast.parse(gold))
                        except (SyntaxError, ValueError, KeyError):
                            pass
                    result["seconds"] = round(time.monotonic() - start, 2)
                    return result
                if name == "Grep":
                    out = "\n".join(
                        [
                            f"{p}:{j}:{s}"
                            for p, c in files.items()
                            for j, s in enumerate(c.splitlines(), 1)
                            if a["pattern"].lower() in s.lower()
                        ][:40]
                    )
                elif name == "Lookup":
                    out = hints(a["query"])
                else:
                    offset = max(1, a.get("offset", 1))
                    out = "\n".join(
                        f"{j}\t{s}"
                        for j, s in enumerate(src.splitlines(), 1)
                        if offset <= j < offset + a.get("limit", 2000)
                    )
                replies.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": out or "No match",
                    }
                )
            if not replies:
                break
            messages.append({"role": "user", "content": replies})
    result["seconds"] = round(time.monotonic() - start, 2)
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        db = root / "state.db"
        files = fixture()
        for f, src in files.items():
            (root / f).parent.mkdir(exist_ok=True)
            (root / f).write_text(src, newline="\n")
            if not f.startswith("jobs/"):
                ao.observe(root, db, "bench", f, 1, src)
        assert db.exists() and "policy.retry_delay" in ao.brief(root, db, "bench", "retry_delay")
        jobs = [
            (m, a, i, root, db, files)
            for i in ([0, 1, 2, 4] if "--diagnose" in sys.argv else range(len(CASES)))
            for m in ["claude-haiku-5-5", "claude-sonnet-5-5"]
            for a in (
                ["baseline", "locations", "targeted", "ranges"]
                if "--diagnose" in sys.argv
                else ["targeted"]
                if "--targeted" in sys.argv
                else ["baseline", "lookup", "locations", "evidence"]
            )
        ]
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            for future in concurrent.futures.as_completed([pool.submit(trial, j) for j in jobs]):
                print(json.dumps(future.result()), flush=True)
