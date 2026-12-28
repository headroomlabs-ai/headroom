"""Run the release compression gate with Inspect AI. See release_agents.md."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from headroom import compress

BASELINE = Path(__file__).with_name("release_agents.json")
# The second file and answer must both survive compression. The replay model
# reads them from the tool messages, never from the fixture or scoring target.
CASES = {
    "logs": ("build.log", "worker-17.log", "DISK_FULL_72"),
    "search": ("search.txt", "src/router.py", "ROUTE_DENIED_19"),
    "repo": ("tree.txt", "config/jobs.json", "QUEUE_PAUSED_83"),
}


def files() -> dict[str, str]:
    corpus = {}
    for name, (index, path, answer) in CASES.items():
        if name == "logs":
            rows = [f"INFO worker {i} completed batch successfully" for i in range(500)]
        elif name == "search":
            rows = [
                f"src/services/routing/plugins/plugin_{i}.py:24: register_route(handler_{i})"
                for i in range(500)
            ]
        else:
            rows = [f"config/region_{i}/settings.json" for i in range(500)]
        rows.insert(213, f"ERROR failed job: inspect {path}")
        corpus[index] = "\n".join(rows)

        if name == "repo":
            jobs = [{"id": i, "status": "ok", "retries": 0} for i in range(400)]
            jobs[172].update(status="error", error_code=answer)
            corpus[path] = json.dumps(jobs)
        else:
            lines = (
                [f"INFO processed request {i} in 5 ms" for i in range(500)]
                if name == "logs"
                else [f"register(handler_{i}, route_{i})" for i in range(500)]
            )
            lines.insert(
                172, f"ERROR error_code={answer}" if name == "logs" else f'error_code = "{answer}"'
            )
            corpus[path] = "\n".join(lines)
    return corpus


def compress_result(prompt: str, path: str, text: str) -> str:
    call = {"name": "lookup", "arguments": json.dumps({"path": path})}
    result = compress(
        [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "read", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": "read", "content": text},
        ],
        model="gpt-4o-mini",
        protect_recent=0,
    )
    if not result.tokens_before:
        raise RuntimeError(f"Compression failed for {path}")
    return str(result.messages[-1]["content"])


def run(model: str, log_dir: Path) -> dict[str, dict[str, float]]:
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ChatMessage, ModelOutput, get_model
    from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer
    from inspect_ai.solver import TaskState, generate, use_tools
    from inspect_ai.tool import Tool, tool
    from inspect_ai.util import store

    corpus = files()

    @tool
    def lookup() -> Tool:
        async def execute(path: str) -> str:
            """Read a file from the incident workspace.

            Args:
                path: Relative file path.
            """
            if path not in corpus:
                return "File not found"
            text = corpus[path]
            output = compress_result("Find the failed job and its error_code.", path, text)
            store().set(path, [len(text.encode()), len(output.encode())])
            return output

        return execute

    def replay(messages: list[ChatMessage], *_: Any) -> ModelOutput:
        text = messages[-1].text
        pointer = re.search(r"(?:Start with|failed job: inspect) ([\w./-]+)", text)
        if pointer:
            return ModelOutput.for_tool_call("replay", "lookup", {"path": pointer[1]})
        # JSON rows may become a table with a single error_code header.
        code = re.search(r"\b([A-Z]+_[A-Z]+_\d+)\b", text)
        return ModelOutput.from_content("replay", code[1] if code else "missing")

    # Inspect's match("exact") strips punctuation, including underscores.
    @scorer(metrics=[accuracy()])
    def error_code() -> Scorer:
        async def score(state: TaskState, target: Target) -> Score:
            answer = state.output.completion.strip()
            return Score(value=CORRECT if answer == target.text else INCORRECT, answer=answer)

        return score

    epochs = 1 if model == "replay" else 3
    task = Task(
        name="release_compression",
        dataset=[
            Sample(
                id=name,
                input=f"Start with {index} and follow the failed job's inspect directive. "
                "Use lookup for both files. Return only the error_code value.",
                target=answer,
            )
            for name, (index, _, answer) in CASES.items()
        ],
        solver=[use_tools(lookup()), generate()],
        scorer=error_code(),
        message_limit=8,
    )
    agent = get_model("mockllm/replay", custom_outputs=replay) if model == "replay" else model
    (log,) = eval(
        task,
        model=agent,
        log_dir=str(log_dir),
        display="none",
        epochs=epochs,
        max_samples=1,
        temperature=0,
        max_tokens=256,
        # Keep Inspect from truncating the tool output a second time.
        max_tool_output=65536,
        max_retries=2,
    )
    if log.status != "success" or not log.samples:
        raise RuntimeError(f"Inspect evaluation failed: {log.error}")
    results = {}
    for name, (index, path, _) in CASES.items():
        samples = [s for s in log.samples if s.id == name]
        if len(samples) != epochs:
            raise ValueError(f"Incomplete evaluation for {name}")
        before = after = correct = 0
        for sample in samples:
            if index not in sample.store or path not in sample.store:
                continue
            for key in (index, path):
                raw, compressed = sample.store[key]
                before += raw
                after += compressed
            if sample.scores and sample.scores["error_code"].value == CORRECT:
                correct += 1
        results[name] = {
            "before": before,
            "after": after,
            "saved": 1 - after / before if before else 0,
            "accuracy": correct / epochs,
        }
    return results


def regressions(
    baseline: dict[str, dict[str, float]], results: dict[str, dict[str, float]]
) -> list[str]:
    if baseline.keys() != results.keys():
        raise ValueError("Baseline and evaluated workflows differ")
    failures = []
    for name, expected in baseline.items():
        for metric, tolerance in (("saved", 0.05), ("accuracy", 1 / 3)):
            floor = expected[metric] - tolerance
            value = results[name][metric]
            if value + 1e-9 < floor:
                failures.append(f"{name}: {metric} {value:.1%} below {floor:.1%}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="replay")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()
    if args.update_baseline and args.model != "replay":
        raise SystemExit("Only a successful replay can update the baseline")
    results = run(args.model, args.log_dir)
    report = json.dumps(results, indent=2) + "\n"
    print(report, end="")
    if args.update_baseline:
        if any(r["accuracy"] != 1 or r["saved"] <= 0 for r in results.values()):
            raise SystemExit("Only a successful replay can update the baseline")
        BASELINE.write_text(report, encoding="utf-8", newline="\n")
    else:
        failures = regressions(json.loads(BASELINE.read_text(encoding="utf-8")), results)
        if failures:
            raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
