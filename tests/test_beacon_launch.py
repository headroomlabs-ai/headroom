"""Beacon `launch`: turns and tokens by how Claude Code says it was started.

The section answers how much agent traffic is headless or scheduled rather
than interactive. Claude Code states both in the attribution line at the top
of its `system` prompt; these hold that the split follows that line and adds
back up to the session, that a client which sends no line is its own row, and
that nothing but two short labels from a caller's prompt reaches the payload.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from headroom.cache.prefix_tracker import claude_code_launch
from headroom.telemetry import session as S

VERSION = "2.1.353.a1b"


def system(fields: str, prompt: str = "You are Claude Code.") -> list[dict[str, str]]:
    """A Claude Code `system`: the attribution block, then the prompt."""
    return [
        {"type": "text", "text": f"x-anthropic-billing-header: cc_version={VERSION}; {fields}"},
        {"type": "text", "text": prompt},
    ]


INTERACTIVE = system("cc_entrypoint=cli; cch=00000;")
HEADLESS = system("cc_entrypoint=sdk-cli; cch=00000;")
SCHEDULED = system("cc_entrypoint=sdk-cli; cch=00000; cc_workload=cron;")


class Turn:
    """A RequestOutcome stand-in with only what the section reads."""

    provider = "anthropic"
    model = "claude-haiku-4-5"
    client = "claude-code"
    status_code = 200
    cache_inferred = False
    num_messages = 3

    def __init__(self, *, uncached: int, read: int = 0, write: int = 0, output: int = 10):
        self.uncached_input_tokens = uncached
        self.cache_read_tokens = read
        self.cache_write_tokens = write
        self.original_tokens = uncached + read + write
        self.output_tokens = output


def emit(*turns: tuple[Any, Any]) -> dict[str, Any]:
    """Fold (outcome, request `system`) pairs into one session; return its final row."""
    rows: list[dict[str, Any]] = []
    aggregator = S.SessionAggregator(rows.append)
    for index, (outcome, request_system) in enumerate(turns):
        aggregator.record(
            outcome, now=1000.0 + index * 5.0, launch=claude_code_launch(request_system)
        )
    aggregator.flush_all()
    return rows[-1]


def by_launch(payload: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["entrypoint"], row["workload"]): row for row in payload["launch"]}


def test_interactive_headless_and_scheduled_turns_are_counted_apart_and_add_up():
    payload = emit(
        (Turn(uncached=8, write=43_000), INTERACTIVE),
        (Turn(uncached=8, read=43_000, output=70), INTERACTIVE),
        (Turn(uncached=12, read=20_000, write=900), HEADLESS),
        (Turn(uncached=5, read=30_000, output=400), SCHEDULED),
    )
    rows = by_launch(payload)
    assert {key: row["n"] for key, row in rows.items()} == {
        ("cli", "none"): 2,
        ("sdk-cli", "none"): 1,
        ("sdk-cli", "cron"): 1,
    }
    assert rows["cli", "none"]["cache_write"] == 43_000
    assert rows["cli", "none"]["cache_read"] == 43_000
    assert rows["cli", "none"]["output"] == 80
    assert rows["sdk-cli", "none"]["uncached"] == 12
    assert rows["sdk-cli", "cron"]["cache_read"] == 30_000
    assert rows["sdk-cli", "cron"]["output"] == 400
    assert sum(row["n"] for row in rows.values()) == payload["session"]["turns"]
    for column in ("original", "output", "cache_read", "cache_write", "uncached"):
        assert sum(row[column] for row in rows.values()) == payload["tokens"][column], column


@pytest.mark.parametrize(
    "request_system",
    [
        None,
        "You are a helpful assistant.",
        [{"type": "text", "text": "You are a helpful assistant."}],
        # The header later in the prompt is the prompt's own text, not the line.
        [{"type": "text", "text": "Be brief."}, INTERACTIVE[0]],
    ],
)
def test_a_request_without_the_line_is_the_none_row(request_system):
    payload = emit((Turn(uncached=500), request_system))
    assert list(by_launch(payload)) == [("none", "none")]
    assert payload["launch"][0]["uncached"] == 500


def test_only_two_short_labels_from_the_line_can_reach_the_payload():
    """The line is text a caller controls. A value that is not a short
    identifier is reported as `other`, and the rest of the line never is."""
    secret = "sk-ant-api03-" + "a" * 40
    payload = emit(
        (Turn(uncached=1), system("cc_entrypoint=CLI; cc_workload=Cron;")),
        (Turn(uncached=1), system(f"cc_entrypoint={secret}; cc_workload=cron;")),
        (Turn(uncached=1), system("cc_entrypoint=cli; cc_workload=read /home/me/notes.txt;")),
        (Turn(uncached=1), system("cc_entrypoint=" + "x" * 5000 + "; cc_workload=cron;")),
        (Turn(uncached=1), system("cc_repo=acme/billing; cc_user=me@example.com;")),
    )
    assert set(by_launch(payload)) == {
        ("cli", "cron"),
        ("other", "cron"),
        ("cli", "other"),
        # The oversized value ran past what is read of the line.
        ("other", "none"),
        ("none", "none"),
    }
    sent = json.dumps(payload)
    for leaked in (VERSION, "cc_version", secret, "notes.txt", "acme", "example.com", "xxxxx"):
        assert leaked not in sent, leaked


def test_the_rows_are_capped_and_the_overflow_still_adds_up():
    turns = [(Turn(uncached=7), system(f"cc_entrypoint=made-up-{index};")) for index in range(40)]
    payload = emit(*turns)
    rows = by_launch(payload)
    assert len(rows) == S.MAX_LAUNCH_ROWS
    assert rows["other", "other"]["n"] == 40 - (S.MAX_LAUNCH_ROWS - 1)
    assert sum(row["n"] for row in rows.values()) == 40
    assert sum(row["uncached"] for row in rows.values()) == payload["tokens"]["uncached"]


def test_the_proxy_reads_the_line_from_a_real_request_and_does_not_carry_it_over(monkeypatch):
    """The wiring, end to end: the handler notes the line when the request
    arrives and its outcome is folded later; the next request, which has no
    line, must not inherit it."""
    from tests.test_header_isolation import _make_anthropic_app

    monkeypatch.setenv("HEADROOM_BEACON", "on")
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.delenv("HEADROOM_TELEMETRY", raising=False)
    rows: list[dict[str, Any]] = []
    aggregator = S.SessionAggregator(rows.append)
    monkeypatch.setattr(S, "_aggregator", aggregator)

    client, _ = _make_anthropic_app()
    body = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
    for request_system in (SCHEDULED, None):
        request_body = {**body, "system": request_system} if request_system else body
        response = client.post("/v1/messages", headers=headers, json=request_body)
        assert response.status_code == 200, response.text
    aggregator.flush_all()

    assert {key: row["n"] for key, row in by_launch(rows[-1]).items()} == {
        ("sdk-cli", "cron"): 1,
        ("none", "none"): 1,
    }
    assert VERSION not in json.dumps(rows[-1])
