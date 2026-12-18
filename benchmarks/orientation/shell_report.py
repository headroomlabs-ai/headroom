"""Summarize paired input, output, quality and output regressions."""

import json
import sys
from collections import Counter
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
table = {(r["model"], r["case"], r["arm"]): r for r in rows}
assert len(table) == len(rows)
arms = (
    ("base", "full", "caller", "decoy")
    if any(r["arm"] == "full" for r in rows)
    else ("base", "map", "snippet")
)
assert len(rows) == 6 * len(arms) * len({r["model"] for r in rows})
print("model arm n correct in out cached invalid output% weighted5% output_up (warm) direct_edits")
for m in sorted({r["model"] for r in rows}):
    cases = [i for i in range(6) if all((m, i, a) in table for a in arms)]
    if not cases:
        continue
    for arm in arms:
        g = [table[m, i, arm] for i in cases]
        ok, inp, out, cache, invalid = [
            sum(r[k] for r in g) for k in ["correct", "input", "output", "cached", "invalid"]
        ]
        if arm == "base":
            bi = inp
            bo = out
        higher = [
            r["case"]
            for r in g
            if r["hint"] and r["output"] > table[m, r["case"], "base"]["output"]
        ]
        print(
            m,
            arm,
            len(g),
            ok,
            inp,
            out,
            cache,
            invalid,
            round(100 * (out / bo - 1), 1),
            round(100 * ((inp + 5 * out) / (bi + 5 * bo) - 1), 1),
            higher,
            sum(r["tools"] == ["Edit"] for r in g),
        )
for arm in arms:
    print(arm, Counter(t.split(":")[0] for r in rows if r["arm"] == arm for t in r["tools"]))
