"""Aggregate complete paired trials and show sensitivity to output pricing."""

import json
import sys
from pathlib import Path

rows = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()]
assert len(rows) == len({(r["case"], r["arm"], r["model"]) for r in rows}) == 80
for model in sorted({r["model"] for r in rows}) + ["both"]:
    for arm in ("baseline", "lookup", "locations", "evidence", "targeted"):
        group = [r for r in rows if r["arm"] == arm and model in ("both", r["model"])]
        a, b, c, d = [sum(r[k] for r in group) for k in ["input", "output", "correct", "seconds"]]
        print(
            model,
            arm,
            len(group),
            c,
            a,
            b,
            a + b,
            a + 5 * b,
            sum(len(r["tools"]) for r in group),
            sum("Lookup" in r["tools"] for r in group),
            sum(bool(r["hint_chars"]) for r in group),
            round(d / len(group), 2),
            sum(r["cached"] for r in group),
        )
