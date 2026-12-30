import contextvars

from headroom.proxy.helpers import extract_tags
from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.project_context import (
    classify_project,
    get_current_project,
    set_current_project,
)
from headroom.proxy.project_name_policy import PROJECT_NAME_MAX_LENGTH, sanitize_project_name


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


def test_outcome_sanitizes_raw_tagged_project():
    set_current_project(None)
    assert _outcome(tags={"project": "  tagged/project\x00 "}).project == "tagged/project"
    assert _outcome(tags={"project": "a" * 300}).project == "a" * PROJECT_NAME_MAX_LENGTH
    assert _outcome(tags={"project": "   "}).project is None


def test_project_name_is_decoded_exactly_once():
    assert classify_project({"x-headroom-project": "literal%2520name"}) == "literal%20name"
    # Re-normalizing an already-decoded name never changes it.
    assert sanitize_project_name("literal%20name") == "literal%20name"
    set_current_project("literal%20name")
    try:
        assert get_current_project() == "literal%20name"
    finally:
        set_current_project(None)


def _bind_like_chat_handler(headers):
    """Replay the chat handler's project binding and tag assignment."""
    project = classify_project(headers) or get_current_project()
    set_current_project(project)
    tags = extract_tags(headers)
    if project:
        tags["project"] = project
    else:
        tags.pop("project", None)
    return tags


def _stream_outcome(tags):
    return RequestOutcome.from_stream(
        body={"messages": [{"role": "user", "content": "hi"}]},
        provider="openai",
        model="auto:fast",
        request_id="req-stream",
        original_tokens=10,
        optimized_tokens=8,
        output_tokens=5,
        tokens_saved=2,
        transforms_applied=[],
        total_latency_ms=1.0,
        overhead_ms=0.1,
        tags=tags,
        client=None,
    )


def test_streaming_finalizer_keeps_one_identity_in_both_contexts():
    def run():
        tags = _bind_like_chat_handler({"x-headroom-project": "literal%2520name"})
        same = _stream_outcome(tags).project
        fresh = contextvars.Context().run(_stream_outcome, tags).project
        return same, fresh

    assert contextvars.copy_context().run(run) == ("literal%20name", "literal%20name")


def test_streaming_finalizer_preserves_no_header_binding():
    def run():
        set_current_project("bound/by-prefix")
        tags = _bind_like_chat_handler({})
        same = _stream_outcome(tags).project
        fresh = contextvars.Context().run(_stream_outcome, tags).project
        return same, fresh

    assert contextvars.copy_context().run(run) == ("bound/by-prefix", "bound/by-prefix")
