from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.project_context import set_current_project


def _outcome(**overrides):
    values = {
        "request_id": "req-1",
        "provider": "openai",
        "model": "auto:fast",
        "original_tokens": 10,
        "optimized_tokens": 8,
        "output_tokens": 5,
        "tokens_saved": 2,
        "attempted_input_tokens": 10,
    }
    values.update(overrides)
    return RequestOutcome(**values)


def test_outcome_captures_project_at_construction():
    set_current_project("kryptt/hr-fleet")
    try:
        assert _outcome().project == "kryptt/hr-fleet"
    finally:
        set_current_project(None)


def test_outcome_explicit_project_wins():
    set_current_project("from/context")
    try:
        assert _outcome(project="explicit/project").project == "explicit/project"
    finally:
        set_current_project(None)


def test_outcome_promotes_tagged_project():
    set_current_project(None)
    outcome = _outcome(tags={"project": "tagged/project"})
    assert outcome.project == "tagged/project"
