"""Claude stress run. Bash and Edit only, with full, caller-only and irrelevant history."""

import concurrent.futures
import json
import tempfile
from pathlib import Path

import shell
from shell import ao

shell.TOOLS = [t for t in shell.TOOLS if t["name"] in ("Bash", "Edit")]
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        files, gold = shell.fixture()
        for path, src in files.items():
            (root / path).parent.mkdir(exist_ok=True)
            (root / path).write_text(src, newline="\n")
        jobs = []
        for mode in ("base", "full", "caller", "decoy"):
            db = root / (mode + ".db")
            for path, src in files.items():
                if (
                    mode == "base"
                    or (mode == "caller" and not path.endswith("entry.py"))
                    or (mode == "decoy" and not path.endswith("legacy.py"))
                ):
                    continue
                event = {
                    "tool_name": "Bash",
                    "tool_input": {"command": f"cd /repo && sed -n '1,300p' {path} | head -300"},
                    "tool_response": {"stdout": src},
                    "hook_event_name": "PostToolUse",
                    "session_id": "bench",
                    "cwd": str(root),
                }
                ao.hook(root, db, event)
            for model in shell.MODELS[:2]:
                for i in range(6):
                    jobs.append((model, i, mode, root, db, files, gold))

        def run(job):
            row = shell.trial(job)
            if job[2] != "base" and job[1] != 3:
                assert row["hint"]
            return row

        jobs.sort(key=lambda j: (j[1], j[0]))
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            for f in concurrent.futures.as_completed([pool.submit(run, j) for j in jobs]):
                print(json.dumps(f.result()), flush=True)
