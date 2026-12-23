"""Local-only replay using parent Agent prompts and verified historical observations."""

import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from itertools import islice
from pathlib import Path

import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "headroom"))
import agent_orientation as ao


def replay(root, folder, start, end, index=None):
    stats = Counter()
    enc = tiktoken.get_encoding("o200k_base")
    for family in sorted(folder.glob("*/subagents")):
        sid = family.parent.name
        events = []
        prompts = {}
        targets = defaultdict(list)
        children = {}
        for file in [folder / (sid + ".jsonl"), *family.glob("*.jsonl")]:
            if not file.exists():
                continue
            meta = file.with_suffix(".meta.json")
            child = file.stem
            first = None
            calls = {}
            for line in file.open():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                t = r.get("timestamp", "")
                if not start <= t[:10] <= end or not r.get("message"):
                    continue
                if first is None:
                    first = t
                if r.get("cwd") != str(root):
                    continue
                blocks = r["message"].get("content")
                if not isinstance(blocks, list):
                    continue
                for b in blocks:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use":
                        args = b.get("input") or {}
                        name = b.get("name")
                        calls[b["id"]] = (name, args)
                        if name in ("Agent", "Task"):
                            prompts.setdefault(b["id"], (t, args))
                    if b.get("type") != "tool_result" or b.get("is_error"):
                        continue
                    name, args = calls.get(b.get("tool_use_id"), (None, None))
                    if name not in ("Read", "Bash", "Grep"):
                        continue
                    try:
                        for item in islice(
                            ao.observations(root, name, args, r.get("toolUseResult")), 8
                        ):
                            if item[0].endswith(".py"):
                                events.append((t, 1, child, item))
                    except (TypeError, ValueError, KeyError, AttributeError):
                        continue

                    paths = (
                        [args.get("file_path", "")]
                        if name == "Read"
                        else re.findall(r"[\w./-]+\.py\b", args.get("command", ""))
                    )
                    if len(set(paths)) == 1 and paths[0].endswith(".py"):
                        path = root / paths[0]
                        if path.is_relative_to(root):
                            targets[child].append((t, str(path.relative_to(root))))
            if meta.exists() and first:
                children[child] = json.loads(meta.read_text()).get("toolUseId")
        stats["children"] += len(children)
        for child, key in children.items():
            if key in prompts:
                t, args = prompts[key]
                events.append((t, 0, child, args))
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "db"
            for t, kind, child, data in sorted(events, key=lambda e: e[:2]):
                now = datetime.fromisoformat(t).timestamp()
                if kind:
                    stats["observations"] += 1
                    try:
                        ao.observe(root, db, sid, *data, now=now)
                    except (OSError, ValueError, SyntaxError, RecursionError):
                        pass
                    continue
                stats["dispatches"] += 1
                if data.get("isolation") or data.get("resume"):
                    continue
                task = data.get("prompt", "")
                snippet = "--excerpts" in sys.argv
                if snippet and ao.independent(data):
                    continue  # the live hook sends these no excerpt
                hint = ao.brief(root, db, sid, task, True, now=now, index=index, excerpts=snippet)
                early = [p for stamp, p in sorted(targets[child]) if stamp >= t][:3]
                stats["early_python"] += bool(early)
                if not hint:
                    continue
                if snippet and ao.linked_excerpts(hint):
                    stats["linked"] += 1
                    stats["linked_hit"] += bool(
                        set(re.findall(r"(?m)^([\w./-]+\.py)$", hint)).intersection(early)
                    )
                stats["shown"] += 1
                stats["tokens"] += len(enc.encode_ordinary(hint))
                paths = set(re.findall(r"(?m)^([\w./-]+\.py)(?::|$)", hint))
                stats["hit"] += bool(paths.intersection(early))
                stats["novel"] += any(Path(p).name not in task for p in paths.intersection(early))
                stats["first"] += bool(early and early[0] in paths)
    print(dict(stats))


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        index = None
        if "--index" in sys.argv:
            index = Path(tmp) / "defs"
            print(ao.build_index(root, index))
        replay(root, Path(sys.argv[2]), *sys.argv[3:5], index=index)
