"""Write one evidence row for every output increase, without inferring causality."""

import csv
import json
import sys
from pathlib import Path


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


audit = {(r["stress"], r["model"], r["case"], r["arm"]): r for r in read(sys.argv[3])}
out = csv.writer(sys.stdout)
out.writerow(
    [
        "suite",
        "model",
        "case",
        "arm",
        "hint_chars",
        "output_delta",
        "calls_delta",
        "rounds_delta",
        "invalid_delta",
        "reasoning_delta_if_reported",
        "baseline_trace",
        "trial_trace",
        "repeat_output_delta",
        "repeat_reasoning_delta_if_reported",
        "repeat_args_char_delta",
        "repeat_prose_char_delta",
        "repeat_baseline_output_by_round",
        "repeat_trial_output_by_round",
        "repeat_before_edit_delta",
        "repeat_edit_round_delta",
        "classification",
    ]
)
for stress, path in enumerate(sys.argv[1:3]):
    data = {(r["model"], r["case"], r["arm"]): r for r in read(path)}
    for (m, i, a), r in sorted(data.items()):
        base = data[m, i, "base"]
        delta = r["output"] - base["output"]
        if delta <= 0:
            continue
        row = [
            "bash" if stress else "choice",
            m,
            i,
            a,
            r["hint"],
            delta,
            len(r["tools"]) - len(base["tools"]),
            r["rounds"] - base["rounds"],
            r["invalid"] - base["invalid"],
            r["reasoning"] - base["reasoning"] if m.startswith("gpt") else "",
            str(base["tools"]),
            str(r["tools"]),
        ]
        if r["hint"]:
            left = audit[bool(stress), m, i, "base"]
            right = audit[bool(stress), m, i, a]
            row.extend(
                [
                    right["output"] - left["output"],
                    right["reasoning"] - left["reasoning"] if m.startswith("gpt") else "",
                ]
            )
            for k in ["args_chars", "prose_chars"]:
                row.append(sum(s[k] for s in right["usage"]) - sum(s[k] for s in left["usage"]))
            row.extend([str([s["out"] for s in x["usage"]]) for x in [left, right]])
            final = right["usage"][-1]["out"] - left["usage"][-1]["out"]
            diff = right["output"] - left["output"]
            row.extend(
                [
                    diff - final,
                    final,
                    "reversed on repeat"
                    if diff <= 0
                    else "more exploration output"
                    if diff - final > 0
                    else "more final-round output",
                ]
            )
        else:
            row.extend([""] * 8 + ["identical input, no hint"])
        out.writerow(row)
