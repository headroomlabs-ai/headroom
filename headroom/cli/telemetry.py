"""``headroom telemetry`` — show exactly what the beacon would send.

The beacon is opt-OUT and on by default. "The receiver is open source, go read
worker.js" is a good answer to what happens to the data, but it is a poor
answer to what LEAVES YOUR MACHINE — that requires reading two files, trusting
that the copy on GitHub matches the copy installed, and reconstructing a
payload by hand.

This prints the real thing: the current process's resource attributes and a
session payload built by the same `_Session.payload()` the beacon uses, with
representative counters folded in. Nothing here is a mock-up of the schema; if
a field can appear on the wire, it appears here.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import click

from .main import main


def _example_turns() -> list[Any]:
    """Three turns of one conversation, as the proxy would describe them.

    A turn that answers three tool calls and has one result folded behind a
    retrieval marker, a turn that answers one call, and a turn in which the
    fold is retrieved alongside a search. The marker is a made-up digest: it
    links the retrieval to its fold in memory and is never part of the payload.
    """
    from headroom.telemetry.turns import TOOL_CATEGORIES, TurnObservation

    def calls(**by_category: int) -> tuple[int, ...]:
        return tuple(by_category.get(category, 0) for category in TOOL_CATEGORIES)

    marker = "0f" * 12
    # A one-hour cache on a system prompt and tools the three turns share.
    cache: dict[str, Any] = {
        "ttl": "1h",
        "breakpoints": 3,
        "endpoint": "openai",
        "expected_cached": 12_000,
        "cache_ttl_s": 3_600,
        "model": "example",
        "system_digest": 1,
        "tools_digest": 1,
    }
    return [
        TurnObservation(
            **cache,
            family="gpt",
            messages=3,
            context=(3_000, 9_000, 400, 300, 21_000, 0, 0, 0),
            assistant_index=1,
            tool_calls=3,
            tool_categories=calls(read=1, bash=1, mcp=1),
            new_results=3,
            folds=[
                (1_500, 1_500, "passthrough", []),
                (2_500, 1_900, "lossless", []),
                (17_000, 1_200, "lossy_retrievable", [marker]),
            ],
        ),
        TurnObservation(
            **cache,
            family="gpt",
            messages=5,
            context=(3_000, 9_000, 400, 500, 5_300, 0, 0, 0),
            assistant_index=3,
            tool_calls=1,
            tool_categories=calls(edit=1),
            new_results=1,
            folds=[(700, 700, "passthrough", [])],
        ),
        TurnObservation(
            **cache,
            family="gpt",
            messages=7,
            context=(3_000, 9_000, 400, 800, 22_500, 0, 0, 0),
            assistant_index=5,
            tool_calls=2,
            tool_categories=calls(retrieve=1, grep=1),
            new_results=2,
            folds=[(17_000, 17_000, "passthrough", []), (200, 200, "passthrough", [])],
            retrievals=[(marker, "lossy_retrievable")],
        ),
    ]


class _ExampleTurn:
    """Stands in for the proxy's capture of one request."""

    skipped = False
    conversation = None

    def __init__(self, observation: Any) -> None:
        self._observation = observation

    def observation(self, transforms_applied: Any) -> Any:
        return self._observation

    def after_read(self, fold: Any) -> bool:
        return False

    def conversation_or(self, key: str | None) -> str | None:
        return key


def _sample_payload() -> dict[str, Any]:
    """One session payload, built through the real aggregator.

    Uses the actual fold path rather than hand-writing a dict, so this cannot
    drift from what is sent. The token counts are invented; the SHAPE — every
    key, and the fact that every value is a counter, a ratio or a bounded slug
    — is exactly what a real session produces.
    """
    from headroom.telemetry import session as telemetry_session
    from headroom.telemetry.turns import TURN_TAG

    class _Example:
        provider = "anthropic"
        model = "gpt-4o"
        original_tokens = 120_000
        attempted_input_tokens = 40_000
        optimized_tokens = 90_000
        provider_input_tokens = 90_000
        output_tokens = 1_200
        tokens_saved = 30_000
        cache_read_tokens = 60_000
        cache_write_tokens = 8_000
        cache_write_5m_tokens = 6_000
        cache_write_1h_tokens = 2_000
        uncached_input_tokens = 22_000
        status_code = 200
        total_latency_ms = 4_200.0
        overhead_ms = 48.0
        ttfb_ms = 900.0
        num_messages = 140
        client = "claude_code"
        transforms_applied = ("crush",)
        tags: dict[str, Any] = {}
        waste_signals = {"reread": 900, "reread_compressed": 400, "json_bloat": 50}
        stop_reason = "tool_use"
        # Tells one conversation's turns from another's, in memory only. New
        # on every call, so the example never continues an earlier one.
        conversation_key = uuid.uuid4().hex

    rows: list[dict[str, Any]] = []
    aggregator = telemetry_session.SessionAggregator(rows.append)
    for index, turn in enumerate(_example_turns()):
        outcome = _Example()
        outcome.tags = {TURN_TAG: _ExampleTurn(turn)}
        aggregator.record(outcome, now=1_000.0 + index * 45.0)
    aggregator.flush_all()
    return rows[-1]


@main.command()
@click.option(
    "--show",
    "show",
    is_flag=True,
    help="Print the exact payload the beacon would send, as JSON.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print JSON only, with no explanatory footer. Implies --show.",
)
def telemetry(show: bool, as_json: bool) -> None:
    """Show what Headroom's telemetry beacon collects, and whether it is on.

    \b
    Examples:
        headroom telemetry           Current state and the two switches
        headroom telemetry --show    The exact payload, field by field
    """
    from headroom.telemetry.beacon import beacon_off_reason, is_telemetry_enabled
    from headroom.telemetry.session import (
        DEFAULT_ENDPOINT,
        SCHEMA_VERSION,
        _gzip_enabled,
        read_install_id,
        resource_attributes,
    )

    beacon_off_by = beacon_off_reason()
    beacon_on = beacon_off_by is None
    local_on = is_telemetry_enabled()
    known_id = read_install_id()
    # Reported because it changes what goes on the wire, and because while the
    # transport is staged this is the fastest way to answer "was that upload
    # compressed?" without instrumenting anything.
    gzip_on = _gzip_enabled()

    if show or as_json:
        report = {
            "beacon_enabled": beacon_on,
            "schema_version": SCHEMA_VERSION,
            "endpoint": DEFAULT_ENDPOINT,
            "gzip": gzip_on,
            "install_id": known_id,
            # create_install_id=False, and it is load-bearing: the default
            # mints and persists an id, so building this report would be the
            # act that identifies the machine. Filtering the id out of the
            # OUTPUT is not enough -- by then the file exists.
            "resource": resource_attributes(create_install_id=False),
            "session_event": _sample_payload(),
        }
        click.echo(json.dumps(report, indent=2, sort_keys=True))
        if as_json:
            return
        click.echo()
        click.echo(
            "The COUNTS above are made up. The FIELDS are not: this payload is built\n"
            "by the same code the beacon uses, so every key that can ever be sent is\n"
            "shown, and no other key can be.\n"
            "\n"
            "Every value is a counter, a ratio, or a slug from a fixed list in the\n"
            "source. No prompts, code, file paths, project names or error text can\n"
            "appear. A tool is reported only as one of a fixed list of categories\n"
            "(read, bash, grep, ...; any other tool is `mcp` or `other`), never by\n"
            "its own name. `turns.rows` is a capped, unordered sample of single\n"
            "model calls, each a string of small integers: counts, power-of-two size\n"
            "buckets and positions in those fixed lists. The prompt-cache fields\n"
            "(`ttl`, `gap_ratio`, `shared_gap`, `read_ratio`, `cold`, `endpoint`) are\n"
            "buckets and fixed names too, and no time of day is sent. See\n"
            "headroom/telemetry/session.py and headroom/telemetry/turns.py for what\n"
            "is built, and deploy/beacon/worker.js for the allowlist it is filtered\n"
            "through on arrival. Your install_id is a random UUID, not a machine\n"
            "fingerprint; delete ~/.headroom/install_id to reset it. Your IP is\n"
            "never read."
        )
        return

    click.echo(f"Upload beacon:   {'ON (opt-out)' if beacon_on else f'OFF ({beacon_off_by})'}")
    click.echo(f"Local stats:     {'ON' if local_on else 'OFF (opt-in)'}")
    click.echo(f"Endpoint:        {DEFAULT_ENDPOINT}")
    click.echo(
        f"Compression:     {'gzip' if gzip_on else 'off (plain JSON)'}"
        f"{'' if gzip_on else '   — enable: HEADROOM_BEACON_GZIP=1'}"
    )
    click.echo(f"Install ID:      {known_id or '(none yet — created on first upload)'}")
    click.echo()
    if beacon_on:
        click.echo(
            "Turn the beacon off:   HEADROOM_TELEMETRY=off   (deprecated alias: HEADROOM_BEACON=off, or DO_NOT_TRACK=1)"
        )
    click.echo("See the exact payload: headroom telemetry --show")
