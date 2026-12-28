"""Release benchmark policy and real, credential-free Inspect trajectories."""

import json
from pathlib import Path

import pytest

from benchmarks.release_agents import BASELINE, CASES, regressions


def test_gate_checks_each_workflow_and_tolerates_small_drift() -> None:
    reference = {"logs": {"saved": 0.75, "accuracy": 1.0}}
    assert not regressions(reference, {"logs": {"saved": 0.71, "accuracy": 1.0}})
    assert regressions(reference, {"logs": {"saved": 0.69, "accuracy": 1.0}}) == [
        "logs: saved 69.0% below 70.0%"
    ]
    assert regressions(reference, {"logs": {"saved": 0.99, "accuracy": 0.5}}) == [
        "logs: accuracy 50.0% below 66.7%"
    ]


def test_gate_rejects_missing_or_unbaselined_workflows() -> None:
    with pytest.raises(ValueError, match="workflows"):
        regressions({"logs": {}}, {"search": {}})


def test_replay_runs_two_tools_and_matches_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    pytest.importorskip("inspect_ai")
    from inspect_ai.log import read_eval_log

    from benchmarks.release_agents import run

    results = run("replay", tmp_path)
    assert set(results) == set(CASES)
    assert not regressions(json.loads(BASELINE.read_text()), results)
    for metrics in results.values():
        assert metrics["accuracy"] == 1
        assert metrics["before"] > metrics["after"] > 0
    (trajectory,) = tmp_path.glob("*.eval")
    samples = read_eval_log(trajectory, resolve_attachments=True).samples
    assert samples and len(samples) == len(CASES)
    for sample in samples:
        outputs = [m.text for m in sample.messages if m.role == "tool"]
        assert len(outputs) == 2
        assert sum(len(text.encode()) for text in outputs) == results[str(sample.id)]["after"]


def test_replay_detects_lost_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    pytest.importorskip("inspect_ai")
    from benchmarks import release_agents

    original = release_agents.compress_result

    def drop_clue(prompt: str, path: str, text: str) -> str:
        result = original(prompt, path, text)
        return result.replace("DISK_FULL_72", "UNKNOWN")

    monkeypatch.setattr(release_agents, "compress_result", drop_clue)
    results = release_agents.run("replay", tmp_path)
    assert results["logs"]["accuracy"] == 0
    assert results["search"]["accuracy"] == 1
    assert regressions(json.loads(BASELINE.read_text()), results) == [
        "logs: accuracy 0.0% below 66.7%"
    ]


@pytest.mark.parametrize(("model", "accuracy"), [("replay", 0.0), ("openai/example", 1.0)])
def test_baseline_update_rejects_failed_or_live_runs(
    model: str, accuracy: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmarks import release_agents

    baseline = tmp_path / "reference.json"
    monkeypatch.setattr(release_agents, "BASELINE", baseline)
    monkeypatch.setattr("sys.argv", ["release_agents", "--model", model, "--update-baseline"])
    monkeypatch.setattr(release_agents, "run", lambda *_: {"logs": {"accuracy": accuracy}})
    with pytest.raises(SystemExit, match="successful replay"):
        release_agents.main()
    assert not baseline.exists()


def test_replay_ignores_only_surrounding_whitespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HEADROOM_OFFLINE", "1")
    pytest.importorskip("inspect_ai")
    from inspect_ai.model import ModelOutput

    from benchmarks.release_agents import run

    original = ModelOutput.from_content

    def format_answer(model: str, content: str) -> ModelOutput:
        if content == "DISK_FULL_72":
            content += "_"
        return original(model, f" {content}\n")

    monkeypatch.setattr(ModelOutput, "from_content", format_answer)
    results = run("replay", tmp_path)
    assert results["logs"]["accuracy"] == 0
    assert results["search"]["accuracy"] == 1
