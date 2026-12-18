"""Local only. Count successful child tool results once per invocation."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import tiktoken

enc = tiktoken.get_encoding("o200k_base")
counts = Counter()
tokens = Counter()
agents = Counter()
models = Counter()
for f in Path(sys.argv[1]).glob("*/subagents/*.jsonl"):
    calls = {}
    seen = set()
    used = set()
    for row in f.open():
        try:
            r = json.loads(row)
        except ValueError:
            continue
        if not sys.argv[2] <= r.get("timestamp", "")[:10] <= sys.argv[3]:
            continue
        msg = r.get("message") or {}
        blocks = msg.get("content")
        if not isinstance(blocks, list):
            continue
        for b in blocks:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                calls[b["id"]] = (
                    b["name"],
                    (b.get("input") or {}).get("command", ""),
                    msg.get("model", ""),
                )
            uid = b.get("tool_use_id")
            if (
                b.get("type") != "tool_result"
                or b.get("is_error")
                or uid in seen
                or uid not in calls
            ):
                continue
            seen.add(uid)
            name, cmd, model = calls[uid]
            val = b.get("content", "")
            if isinstance(val, list):
                val = "\n".join(x.get("text", "") for x in val if isinstance(x, dict))
            if not isinstance(val, str):
                continue
            n = len(enc.encode_ordinary(val))
            categories = ["all", name if name in ("Bash", "Read", "Grep", "Glob") else "other"]
            if name == "Bash":
                kinds = set(
                    re.findall(
                        r"(?:^|[;&|(\n]\s*|\s)(?:[\w./-]+/)?(rg|grep|sed|cat|head|tail|awk|nl)\s",
                        cmd,
                    )
                )
                if kinds:
                    categories += ["shell_text", *kinds]
                    if re.search(r"&&|[;|\n]", cmd):
                        categories += ["compound"]
                    if "sed" in kinds and re.fullmatch(
                        r"""sed -n ['"]?\d+,\d+p['"]? [\w./-]+\.py""", cmd
                    ):
                        categories += ["simple_sed_py"]
            for group in categories:
                counts[group] += 1
                tokens[group] += n
                used.add(group)
            models[model] += 1
    agents.update(used)
for k, v in counts.most_common():
    print(k, v, tokens[k], agents[k])
print([(k, v) for k, v in models.most_common(5) if k.startswith("claude-")])
