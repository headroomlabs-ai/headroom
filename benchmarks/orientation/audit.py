"""Rerun the exact warm output regressions and their paired baselines with per-response usage."""

import concurrent.futures
import json
import sys
import tempfile
from pathlib import Path

import shell
from shell import ao

if __name__ == "__main__":
    sys.argv.append("--audit")
    for file in sys.argv[1:-1]:
        rows = [json.loads(line) for line in Path(file).read_text().splitlines()]
        base = {(r["model"], r["case"]): r for r in rows if r["arm"] == "base"}
        stress = any(r["arm"] == "decoy" for r in rows)
        if stress:
            shell.TOOLS = [t for t in shell.TOOLS if t["name"] in ("Bash", "Edit")]
            sys.argv.append("--bash-only")
        jobs = set()
        for row in rows:
            k = row["model"], row["case"]
            if row["hint"] and row["output"] > base[k]["output"]:
                jobs.update([(*k, "base"), (*k, row["arm"])])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            files, gold = shell.fixture()
            for path, src in files.items():
                (root / path).parent.mkdir(exist_ok=True)
                (root / path).write_text(src, newline="\n")
                for mode in {j[2] for j in jobs}:
                    if (
                        mode == "base"
                        or (mode == "caller" and not path.endswith("entry.py"))
                        or (mode == "decoy" and not path.endswith("legacy.py"))
                    ):
                        continue
                    ao.observe(
                        root, root / mode, ao.digest(b"bench") if stress else "bench", path, 1, src
                    )
            with concurrent.futures.ThreadPoolExecutor(5) as pool:
                for row in pool.map(
                    shell.trial,
                    [(m, i, a, root, root / a, files, gold) for m, i, a in sorted(jobs)],
                ):
                    row["stress"] = stress
                    print(json.dumps(row), flush=True)
