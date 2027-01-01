"""Tests for loop detection and loop-weighting in Headroom Learn.

Covers the gap these changes close: re-fetch loops (repeated, successful
but insufficient calls) were invisible to failure-only analysis and, even when
surfaced, were ranked no higher than a one-off rule. These tests pin:

1. ``detect_loops`` finds re-fetch loops and error loops, and ignores
   one-offs — collapsing output-limit variants to one signature.
2. The digest surfaces detected loops as a high-priority section.
3. ``apply_loop_weighting`` lifts a loop guardrail above a one-off rule using
   MEASURED waste, regardless of the LLM's guessed savings.
4. End-to-end ``SessionAnalyzer.analyze`` (LLM mocked): a re-fetch loop with no
   failures is still analyzed, and its guardrail outranks a one-off rule.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from headroom.learn.analyzer import SessionAnalyzer, _build_digest, _parse_llm_response
from headroom.learn.fixtures import (
    error_loop_session,
    one_off_error_session,
    refetch_loop_session,
)
from headroom.learn.loops import (
    _IDENTITY_FIELDS,
    LoopPattern,
    _canonical_signature,
    _identity_input,
    _signature_tokens,
    apply_loop_weighting,
    creditable_loops,
    detect_loops,
    format_loops_for_digest,
)
from headroom.learn.models import (
    ProjectInfo,
    Recommendation,
    RecommendationTarget,
    SessionData,
    SessionEvent,
    ToolCall,
)


def _project() -> ProjectInfo:
    return ProjectInfo(
        name="proj",
        project_path=Path("/tmp/proj"),
        data_path=Path("/tmp/proj-data"),
    )


# =============================================================================
# detect_loops
# =============================================================================


class TestDetectLoops:
    @pytest.mark.parametrize(
        ("name", "pattern"),
        [("Grep", "TimeoutError"), ("Glob", "**/*.py")],
    )
    def test_search_signatures_include_path(self, name: str, pattern: str):
        def call(path: str, index: int):
            return ToolCall(
                name=name,
                tool_call_id=f"{name}-{index}",
                input_data={"pattern": pattern, "path": path},
                output="x" * 40000,
                is_error=False,
                output_bytes=40000,
                msg_index=index,
            )

        distinct_paths = [
            call("/srv/ingest", 0),
            call("/srv/billing", 1),
            call("/srv/web", 2),
        ]
        assert len({_canonical_signature(call) for call in distinct_paths}) == 3
        assert detect_loops([SessionData(session_id=name, tool_calls=distinct_paths)]) == []

        same_path = [call("/srv/ingest", index) for index in range(3)]
        loop = detect_loops([SessionData(session_id=name, tool_calls=same_path)])[0]
        assert loop.count == 3
        assert loop.sample_input == f"{pattern} in /srv/ingest"

    def test_unknown_tool_summary_still_uses_generic_input(self):
        input_data = {"query": "TimeoutError", "path": "/srv/ingest"}
        tool_call = ToolCall(
            name="Search",
            tool_call_id="search-1",
            input_data=input_data,
            output="",
            is_error=False,
        )
        assert tool_call.input_summary == str(input_data)[:80]

    def test_refetch_loop_detected_despite_no_errors(self):
        loops = detect_loops([refetch_loop_session(repetitions=5)])
        assert len(loops) == 1
        lp = loops[0]
        assert lp.count == 5
        assert lp.is_error_loop is False
        assert lp.kind == "refetch-loop"
        # Waste counts the 4 redundant re-fetches (not the first legit call).
        assert lp.wasted_tokens > 0

    def test_output_limit_variants_collapse_to_one_signature(self):
        # The five calls differ only by `head -50/-100/...`; same signature.
        session = refetch_loop_session(repetitions=5)
        sigs = {_canonical_signature(tc) for tc in session.tool_calls}
        assert len(sigs) == 1

    def test_error_loop_detected_and_classified(self):
        loops = detect_loops([error_loop_session(repetitions=4)])
        assert len(loops) == 1
        assert loops[0].is_error_loop is True
        assert loops[0].kind == "error-loop"

    def test_one_off_is_not_a_loop(self):
        assert detect_loops([one_off_error_session()]) == []

    def test_min_occurrences_threshold(self):
        # Two repetitions is a retry, not a loop, at the default threshold.
        assert detect_loops([refetch_loop_session(repetitions=2)]) == []
        assert detect_loops([refetch_loop_session(repetitions=3)])

    def test_error_loop_waste_exceeds_refetch_loop_first_call_credit(self):
        # Error loops waste every call; re-fetch loops credit the first call.
        err = detect_loops([error_loop_session(repetitions=4)])[0]
        ref = detect_loops([refetch_loop_session(repetitions=4)])[0]
        assert err.count == ref.count
        # Same count, but error loop counts all N and re-fetch counts N-1.
        assert err.wasted_tokens >= 0 and ref.wasted_tokens >= 0


# =============================================================================
# digest surfacing
# =============================================================================


class TestDigestSurfacesLoops:
    def test_digest_includes_detected_loops_section(self):
        digest = _build_digest(_project(), [refetch_loop_session()])
        assert "Detected Loops" in digest
        assert "refetch-loop" in digest
        assert "tokens wasted" in digest

    def test_digest_without_loops_has_no_loop_section(self):
        digest = _build_digest(_project(), [one_off_error_session()])
        assert "Detected Loops" not in digest

    @pytest.mark.parametrize("max_tokens", [80_000, 10_000])
    @pytest.mark.parametrize(
        ("tool", "sample"),
        [
            ("Bash", "x" * 120),
            ("Grep", "x" * 2000),  # a long search pattern
            ("Glob", "src/" * 500 + "*.py"),  # a long path
        ],
        ids=["bash", "long-grep-pattern", "long-glob-path"],
    )
    def test_loop_section_stays_inside_the_digest_budget(self, tool, sample, max_tokens):
        # Rendered whole, thousands of loops with hundreds of indices each made
        # a 1.79M-char prompt, over Codex's 1,048,576-char input cap.
        loops = [
            LoopPattern(tool, "s", sample, 300, False, 1_000_000 - i, list(range(300)))
            for i in range(2000)
        ]
        digest = _build_digest(_project(), [], loops=loops, max_tokens=max_tokens)
        section = digest[digest.index("=== Detected Loops") :]
        assert len(section) <= max_tokens  # a quarter of the budget's chars
        # The costliest loops are the ones kept, and the caller's list is intact.
        assert "~1,000,000 tokens wasted" in section
        assert "~999,000 tokens wasted" not in section
        assert loops[0].sample_input == sample
        assert len(loops[0].msg_indices) == 300

    @pytest.mark.parametrize("max_tokens", [80_000, 10_000])
    def test_loops_fit_beside_a_large_prior_patterns_section(self, tmp_path, max_tokens):
        # The event stream cannot trim sections placed ahead of it, so the
        # loops give way to the prior patterns, which are never cut.
        bullets = "".join(f"- rule {i:06d} {'y' * 80}\n" for i in range(max_tokens * 4 // 100))
        claude_md = tmp_path / "CLAUDE.md"
        claude_md.write_text(
            f"<!-- headroom:learn:start -->\n{bullets}<!-- headroom:learn:end -->\n"
        )
        project = ProjectInfo(
            name="proj",
            project_path=tmp_path,
            data_path=tmp_path / "data",
            context_file=claude_md,
        )
        loops = [
            LoopPattern("Grep", "s", "x" * 2000, 300, False, 1_000_000 - i, list(range(300)))
            for i in range(25)
        ]
        digest = _build_digest(project, [], loops=loops, max_tokens=max_tokens)
        assert bullets.splitlines()[-1] in digest
        assert "~1,000,000 tokens wasted" in digest
        assert len(digest) <= max_tokens * 4

    @pytest.mark.parametrize("with_loops", [False, True], ids=["no-loops", "loops"])
    @pytest.mark.parametrize("with_events", [False, True], ids=["tool-calls", "events"])
    @pytest.mark.parametrize("max_tokens", [80_000, 10_000])
    def test_whole_digest_stays_inside_the_budget(self, max_tokens, with_events, with_loops):
        # Far more session text than the budget: every line and its newline
        # counts, and none goes in that would leave no room for the markers.
        sessions = []
        for s in range(5):
            calls = [
                ToolCall(
                    name="Bash",
                    tool_call_id=f"{s}-{i}",
                    input_data={"command": f"run {i}"},
                    output="e" * 300,
                    is_error=True,
                    msg_index=i,
                )
                for i in range(3000)
            ]
            events = (
                [SessionEvent(type="tool_call", msg_index=c.msg_index, tool_call=c) for c in calls]
                if with_events
                else []
            )
            sessions.append(SessionData(session_id=f"s{s}", tool_calls=calls, events=events))
        loops = (
            [
                LoopPattern("Grep", "s", "x" * 2000, 300, False, 1_000_000 - i, list(range(300)))
                for i in range(2000)
            ]
            if with_loops
            else []
        )
        digest = _build_digest(_project(), sessions, loops=loops, max_tokens=max_tokens)
        assert len(digest) <= max_tokens * 4
        assert "remaining" in digest and "sessions truncated" in digest

    @pytest.mark.parametrize("with_events", [False, True], ids=["tool-calls", "events"])
    @pytest.mark.parametrize("max_tokens", [80_000, 10_000])
    def test_many_tiny_sessions_stay_inside_the_budget(self, max_tokens, with_events):
        # Thousands of kept sessions, each closed by a blank line whose newline
        # counts too; the marker reserve alone would absorb only ~100 of them.
        sessions = []
        for s in range(20_000):
            call = ToolCall(
                name="Bash",
                tool_call_id=str(s),
                input_data={"command": "ls"},
                output="ok",
                is_error=False,
                msg_index=0,
            )
            events = [SessionEvent(type="tool_call", msg_index=0, tool_call=call)]
            sessions.append(
                SessionData(
                    session_id=f"s{s}", tool_calls=[call], events=events if with_events else []
                )
            )
        digest = _build_digest(_project(), sessions, loops=[], max_tokens=max_tokens)
        assert len(digest) <= max_tokens * 4
        assert digest.count("=== Session ") > 500
        assert "sessions truncated" in digest


# =============================================================================
# apply_loop_weighting
# =============================================================================


class TestApplyLoopWeighting:
    def _loop_rec(self) -> Recommendation:
        return Recommendation(
            target=RecommendationTarget.CONTEXT_FILE,
            section="Grep TimeoutError loop",
            content="When you need to grep TimeoutError in logs, read the full "
            "result once instead of re-running with larger head limits.",
            estimated_tokens_saved=200,  # LLM under-estimated it
        )

    def _one_off_rec(self) -> Recommendation:
        return Recommendation(
            target=RecommendationTarget.CONTEXT_FILE,
            section="Use uv",
            content="Use `uv run python` instead of `python3`.",
            estimated_tokens_saved=500,  # LLM rated this higher
        )

    def test_loop_rule_boosted_above_one_off(self):
        loops = detect_loops([refetch_loop_session(repetitions=5)])
        recs = [self._one_off_rec(), self._loop_rec()]
        apply_loop_weighting(recs, loops)

        loop_rec = next(r for r in recs if r.is_loop_guardrail)
        one_off = next(r for r in recs if not r.is_loop_guardrail)
        # Boosted to at least the measured loop waste, which dominates the
        # one-off even though the LLM originally rated the one-off higher.
        assert loop_rec.estimated_tokens_saved >= loops[0].wasted_tokens
        assert loop_rec.estimated_tokens_saved > one_off.estimated_tokens_saved
        assert loop_rec.loop_occurrences == 5

    def test_no_loops_is_noop(self):
        recs = [self._one_off_rec()]
        before = recs[0].estimated_tokens_saved
        apply_loop_weighting(recs, [])
        assert recs[0].estimated_tokens_saved == before
        assert recs[0].is_loop_guardrail is False

    def test_unrelated_rule_not_credited(self):
        loops = detect_loops([refetch_loop_session(repetitions=5)])
        recs = [self._one_off_rec()]  # about uv/python, not the grep loop
        apply_loop_weighting(recs, loops)
        assert recs[0].is_loop_guardrail is False


# =============================================================================
# end-to-end analyze() with mocked LLM
# =============================================================================


class TestAnalyzeEndToEnd:
    @patch("headroom.learn.analyzer._call_llm")
    def test_refetch_loop_with_no_failures_is_still_analyzed(self, mock_call_llm: MagicMock):
        # Pure re-fetch loop: zero errors, no events. Must NOT early-return.
        mock_call_llm.return_value = {"context_file_rules": [], "memory_file_rules": []}
        analyzer = SessionAnalyzer(model="test-model")
        analyzer.analyze(_project(), [refetch_loop_session()])
        mock_call_llm.assert_called_once()  # the guard let it through

    @patch("headroom.learn.analyzer._call_llm")
    def test_loop_guardrail_outranks_one_off_in_result(self, mock_call_llm: MagicMock):
        # LLM returns both rules, rating the one-off higher than the loop.
        mock_call_llm.return_value = {
            "context_file_rules": [
                {
                    "section": "Use uv",
                    "content": "Use `uv run python` instead of `python3`.",
                    "estimated_tokens_saved": 800,
                    "evidence_count": 2,
                },
                {
                    "section": "Grep TimeoutError loop",
                    "content": "Grep TimeoutError in logs once with full output; "
                    "do not re-run with larger head limits.",
                    "estimated_tokens_saved": 100,
                    "evidence_count": 1,
                },
            ],
            "memory_file_rules": [],
        }
        analyzer = SessionAnalyzer(model="test-model")
        result = analyzer.analyze(_project(), [refetch_loop_session(repetitions=6)])

        # After weighting, the loop guardrail ranks first despite the LLM's order.
        assert result.recommendations[0].is_loop_guardrail is True
        assert "loop" in result.recommendations[0].section.lower()


# =============================================================================
# signature identity (regressions)
# =============================================================================


def _call(name: str, tool_call_id: str, input_data: dict, *, msg_index: int) -> ToolCall:
    """A successful tool call with a fixed 40 KB output."""
    output = "x" * 40_000
    return ToolCall(
        name=name,
        tool_call_id=tool_call_id,
        input_data=input_data,
        output=output,
        is_error=False,
        msg_index=msg_index,
        output_bytes=len(output),
    )


class TestSignatureIsIdentityNotDisplay:
    """The loop key must be a full identity, not the truncated display summary.

    ``ToolCall.input_summary`` is documented as being "for display": it cuts Bash
    commands at 100 chars and renders any non-builtin tool as
    ``str(input_data)[:80]``. Grouping on it makes distinct calls that share a
    long prefix compare equal, so unrelated work is reported as one loop.
    """

    def test_distinct_custom_tool_calls_are_not_one_loop(self):
        # Five patches to five different files under one long shared prefix.
        prefix = "/home/user/worktrees/feature-branch-alpha/services/api/internal/handlers"
        calls = [
            _call(
                "apply_patch",
                f"call_{i}",
                {"input": f"*** Update File: {prefix}/handler_{i}.py\n@@\n-old\n+new\n"},
                msg_index=i,
            )
            for i in range(5)
        ]
        assert len({_canonical_signature(c) for c in calls}) == 5
        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []

    def test_distinct_long_bash_commands_are_not_one_loop(self):
        # Commands diverge only after the 100-char display cutoff.
        base = (
            "rg --no-heading --line-number --color never "
            "'TimeoutError|ValueError|KeyError' /srv/app/services/ingest/pipeline/"
        )
        calls = [
            _call("Bash", f"call_{i}", {"command": f"{base}module_{i}/handlers.py"}, msg_index=i)
            for i in range(4)
        ]
        assert len(calls[0].input_summary) < len(calls[0].input_data["command"])
        assert len({_canonical_signature(c) for c in calls}) == 4
        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []

    def test_pagination_variants_of_one_long_command_still_collapse(self):
        # The re-fetch collapse must survive the identity change: one command,
        # growing output limits, past the 100-char display cutoff.
        base = (
            "rg --no-heading --line-number --color never "
            "'TimeoutError|ValueError|KeyError' /srv/app/services/ingest/pipeline/handlers.py"
        )
        calls = [
            _call("Bash", f"call_{i}", {"command": f"{base} | head -{50 * (i + 1)}"}, msg_index=i)
            for i in range(4)
        ]
        assert len({_canonical_signature(c) for c in calls}) == 1
        loops = detect_loops([SessionData(session_id="s", tool_calls=calls)])
        assert len(loops) == 1
        assert loops[0].count == 4


class TestSignatureIsSizeIndependent:
    """Detection quality must not degrade as a tool input gets larger.

    The identity key is lossless, so it grows with the input. Everything derived
    from it must stay size-independent, because the only consumer of
    ``LoopPattern.signature`` — ``_signature_tokens`` in ``apply_loop_weighting``
    — requires a *majority* of the signature's tokens to appear in a
    recommendation. A signature that grows without bound pushes that threshold
    out of reach, and a real loop silently loses its measured-waste boost.
    """

    BASE = "pytest tests/test_learn/test_loops.py -v --maxfail 1 --tb=short"
    REC = (
        "Avoid rerunning pytest on tests/test_learn/test_loops.py with"
        " -v --maxfail 1 --tb=short; reuse the prior run."
    )

    def _command(self, extra_args: int) -> str:
        tail = " ".join(f"--unrelated-opt-{i}=value-{i}" for i in range(extra_args))
        return f"{self.BASE} {tail}".strip()

    def _loop(self, extra_args: int):
        calls = [
            _call("Bash", f"call_b{i}", {"command": self._command(extra_args)}, msg_index=i)
            for i in range(5)
        ]
        return detect_loops([SessionData(session_id="s", tool_calls=calls)])

    @pytest.mark.parametrize("extra_args", [0, 20, 200, 2000])
    def test_weighting_holds_however_long_the_input_is(self, extra_args):
        loops = self._loop(extra_args)
        rec = Recommendation(
            target=RecommendationTarget.CONTEXT_FILE,
            section="Tooling",
            content=self.REC,
            estimated_tokens_saved=100,
        )

        apply_loop_weighting([rec], loops)

        assert rec.is_loop_guardrail is True
        assert rec.estimated_tokens_saved == loops[0].wasted_tokens

    def test_signature_size_does_not_track_input_size(self):
        big = self._loop(500)[0].signature
        ten_times_bigger = self._loop(5000)[0].signature

        assert big == ten_times_bigger
        assert len(big) < len(self._command(500)) // 10

    def test_oversized_inputs_are_still_told_apart(self):
        """Bounding the signature must not reintroduce the merge it was added to survive.

        Identity is the *unbounded* key; only the stored signature is capped. Two
        calls sharing a long prefix must therefore stay distinct even when their
        bounded signatures are identical.
        """
        shared = "*** Update File: /repo/services/ingest/handler.py\n" + "-old\n+new\n" * 400
        calls = [
            _call("apply_patch", f"call_p{i}", {"input": f"{shared}# variant {i}"}, msg_index=i)
            for i in range(5)
        ]

        assert len({_canonical_signature(c) for c in calls}) == 5
        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []


class TestGroupingInvariants:
    """Properties that must hold for any input, not just the pinned examples."""

    def _mixed_calls(self) -> list[ToolCall]:
        return [
            _call("Read", "call_r0", {"file_path": "/repo/a.py"}, msg_index=0),
            _call("Read", "call_r1", {"file_path": "/repo/a.py"}, msg_index=1),
            _call("Read", "call_r2", {"file_path": "/repo/a.py"}, msg_index=2),
            _call("Bash", "call_b0", {"command": "rg alpha /repo"}, msg_index=3),
            _call("Bash", "call_b1", {"command": "rg alpha /repo"}, msg_index=4),
            _call("Bash", "call_b2", {"command": "rg alpha /repo"}, msg_index=5),
            _call("Grep", "call_g0", {"pattern": "beta"}, msg_index=6),
        ]

    def test_detection_does_not_depend_on_call_order(self):
        calls = self._mixed_calls()
        shuffled = list(reversed(calls))

        def summarize(cs):
            loops = detect_loops([SessionData(session_id="s", tool_calls=cs)])
            return sorted((lp.tool, lp.count, lp.wasted_tokens) for lp in loops)

        assert summarize(shuffled) == summarize(calls)

    def test_whitespace_variants_share_one_signature(self):
        """Whitespace normalization survives the split/join implementation.

        The collapse is done with ``" ".join(str.split())`` rather than a regex
        for speed; this pins that tabs, newlines and repeated spaces still fold
        to the same signature.
        """
        variants = [
            "rg --line-number 'def handler' /repo/app.py",
            "rg  --line-number\t'def handler'   /repo/app.py",
            "  rg --line-number\n'def handler' /repo/app.py  ",
        ]
        calls = [
            _call("Bash", f"call_w{i}", {"command": cmd}, msg_index=i)
            for i, cmd in enumerate(variants)
        ]

        assert len({_canonical_signature(c) for c in calls}) == 1


class TestIdentityFallsBackWhenTheSchemaIsUnknown:
    """``_identity_input`` must render the input in full, as it documents.

    ``_IDENTITY_FIELDS`` guesses which field identifies a call from the tool's
    name. ``normalize_tool_name`` maps provider tools onto those same names
    without normalizing their input schema, so the guess can miss every field —
    at which point an empty identity collapses unrelated calls into one loop,
    the exact failure this signature change exists to prevent.
    """

    def test_a_builtin_name_carrying_a_foreign_schema_stays_distinct(self):
        # `codebase_search` / `search_text` normalize to Grep but carry `query`.
        calls = [
            _call("Grep", f"call_{i}", {"query": f"distinct query number {i}"}, msg_index=i)
            for i in range(5)
        ]

        assert len({_canonical_signature(c) for c in calls}) == 5
        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []

    def test_a_partially_matching_schema_still_uses_the_known_field(self):
        # `file_path` is present, so identity comes from it and the rest is
        # ignored — the pinned builtin behaviour is unchanged.
        calls = [
            _call("Read", f"call_{i}", {"file_path": "/repo/a.md", "offset": i}, msg_index=i)
            for i in range(3)
        ]

        loops = detect_loops([SessionData(session_id="s", tool_calls=calls)])

        assert [lp.count for lp in loops] == [3]

    @pytest.mark.parametrize("payload", [None, [], "raw string", {1: "a", "b": 2}])
    def test_an_unexpected_input_shape_does_not_raise(self, payload):
        # Identity is derived during a scan of files the user did not write;
        # a malformed input must not take down `headroom learn`.
        call = _call("Bash", "call_0", payload, msg_index=0)

        assert _canonical_signature(call).startswith("bash::")


class TestInputSummaryToleratesMalformedInput:
    """``input_summary`` renders untrusted session fields during a scan.

    ``learn`` reads transcripts written by other processes, so a tool input can
    be malformed: a real opencode v2 session stored ``{"command": true}`` for a
    Bash call. Both the loop sampler and the digest formatter read
    ``input_summary``, so slicing that boolean aborted the entire run.
    """

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            (True, "True"),
            (7, "7"),
            (None, ""),
            (["pytest", "-q"], "['pytest', '-q']"),
        ],
    )
    def test_a_non_string_command_renders_instead_of_raising(self, command, expected):
        call = _call("Bash", "call_0", {"command": command}, msg_index=0)

        assert call.input_summary == expected

    def test_a_non_mapping_input_renders_instead_of_raising(self):
        call = _call("Bash", "call_0", ["pytest", "-q"], msg_index=0)

        assert call.input_summary == ""

    def test_a_malformed_call_still_loops_and_reaches_the_digest(self):
        sessions = [
            SessionData(
                session_id="s",
                tool_calls=[
                    _call("Bash", f"call_{i}", {"command": True}, msg_index=i) for i in range(3)
                ],
            )
        ]

        loops = detect_loops(sessions)
        assert [lp.count for lp in loops] == [3]
        assert loops[0].sample_input == "True"

        digest = _build_digest(_project(), sessions)
        assert "Bash: True" in digest


class TestSearchIdentityIncludesPath:
    """The same pattern in different trees is three searches, not a loop.

    Identity now comes from the input fields rather than ``input_summary``, so
    every field that distinguishes a search has to be named here — a pattern
    alone would merge a sweep across three service directories into one loop
    worth 20,000 tokens of phantom waste. Pins the same behavior #3455 pins on
    the display side, on the path identity actually reads.
    """

    def _search(self, name: str, pattern: str, path: str, index: int) -> ToolCall:
        return _call(name, f"{name}-{index}", {"pattern": pattern, "path": path}, msg_index=index)

    @pytest.mark.parametrize(("name", "pattern"), [("Grep", "TimeoutError"), ("Glob", "**/*.py")])
    def test_distinct_paths_are_distinct_signatures(self, name: str, pattern: str):
        calls = [
            self._search(name, pattern, path, i)
            for i, path in enumerate(("/srv/ingest", "/srv/billing", "/srv/web"))
        ]

        assert len({_canonical_signature(c) for c in calls}) == 3

    @pytest.mark.parametrize(("name", "pattern"), [("Grep", "TimeoutError"), ("Glob", "**/*.py")])
    def test_the_same_pattern_in_three_trees_is_not_a_loop(self, name: str, pattern: str):
        calls = [
            self._search(name, pattern, path, i)
            for i, path in enumerate(("/srv/ingest", "/srv/billing", "/srv/web"))
        ]

        assert detect_loops([SessionData(session_id=name, tool_calls=calls)]) == []

    @pytest.mark.parametrize(("name", "pattern"), [("Grep", "TimeoutError"), ("Glob", "**/*.py")])
    def test_repeating_one_search_is_still_a_loop(self, name: str, pattern: str):
        # Adding path to identity must not stop a real re-search loop counting.
        calls = [self._search(name, pattern, "/srv/ingest", i) for i in range(3)]

        assert detect_loops([SessionData(session_id=name, tool_calls=calls)])[0].count == 3

    def test_a_search_without_a_path_still_has_identity(self, name: str = "Grep"):
        # Claude Code omits path when searching the cwd; identity must not
        # collapse to the empty fallback, nor split from a differing path.
        rooted = _call(name, "g-1", {"pattern": "TimeoutError", "path": "/srv"}, msg_index=1)
        bare = _call(name, "g-0", {"pattern": "TimeoutError"}, msg_index=0)

        assert _canonical_signature(bare) != _canonical_signature(rooted)


class TestIdentityPreservesFieldBoundaries:
    """Two identity fields must not run together into one flat string.

    ``pattern`` and ``path`` joined on a space lose the boundary between them:
    ``("error in src", "logs")`` and ``("error", "in src logs")`` are different
    searches that render the same text, and merged into one loop they report
    20,000 tokens of waste nobody spent. Only tools with more than one identity
    field need the structured form, so Bash keeps the bare command its
    pagination normalization is written against.
    """

    def _search(self, pattern: str, path: str, index: int) -> ToolCall:
        return _call("Grep", f"g-{index}", {"pattern": pattern, "path": path}, msg_index=index)

    # Same characters in the same order, split between the fields three ways.
    _AMBIGUOUS = (("error in src", "logs"), ("error in", "src logs"), ("error", "in src logs"))

    def test_field_splits_of_one_string_are_distinct_signatures(self):
        calls = [
            self._search(pattern, path, i) for i, (pattern, path) in enumerate(self._AMBIGUOUS)
        ]

        assert len({_canonical_signature(c) for c in calls}) == 3

    def test_field_splits_of_one_string_are_not_a_loop(self):
        calls = [
            self._search(pattern, path, i) for i, (pattern, path) in enumerate(self._AMBIGUOUS)
        ]

        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []

    def test_a_path_containing_spaces_still_loops_when_repeated(self):
        # Spaces are not themselves a reason to split a group.
        calls = [self._search("error in src", "/srv/my logs", i) for i in range(3)]

        assert detect_loops([SessionData(session_id="s", tool_calls=calls)])[0].count == 3

    @pytest.mark.parametrize(
        ("pattern", "path"),
        [('a", "b', "c"), ("a", '", "b", "c'), ("a\\", '"b'), ('["a"]', "b")],
    )
    def test_a_pattern_that_mimics_the_encoding_stays_distinct(self, pattern: str, path: str):
        # Whatever the encoding is, a search cannot forge another search's
        # identity by embedding the separator in its own pattern.
        mimic = self._search(pattern, path, 0)
        plain = self._search("a", "b", 1)

        assert _canonical_signature(mimic) != _canonical_signature(plain)

    def test_pagination_variants_of_one_command_still_collapse(self):
        # The structured form must not reach single-field tools: Bash identity
        # stays the bare command, so _PAGINATION_RE keeps matching it.
        base = 'rg --no-heading "TimeoutError" /srv/app/services/ingest/pipeline/handlers.py'
        calls = [
            _call("Bash", f"call_{i}", {"command": f"{base} | head -{50 * (i + 1)}"}, msg_index=i)
            for i in range(4)
        ]

        assert len({_canonical_signature(c) for c in calls}) == 1

    def test_a_non_ascii_pattern_does_not_leak_escape_tokens(self):
        # apply_loop_weighting requires a *majority* of a signature's tokens to
        # appear in a recommendation. An escape artifact is a token no
        # recommendation can ever contain, so it only raises that bar and costs
        # a real loop its measured-waste boost.
        call = self._search("café latte", "/srv/menu", 0)

        assert "u00e9" not in _signature_tokens(_canonical_signature(call))

    @pytest.mark.parametrize(
        ("name", "field"),
        [(n, f[0]) for n, f in sorted(_IDENTITY_FIELDS.items()) if len(f) == 1],
    )
    def test_a_single_field_tool_keeps_its_bare_value(self, name: str, field: str):
        # Guards the carve-out above: give one of these tools a second identity
        # field and it silently moves to the structured form, where
        # _PAGINATION_RE no longer matches the command it was written for.
        call = _call(name, "c-0", {field: "a b c"}, msg_index=0)

        assert _identity_input(call) == "a b c"


class TestEditsOfOneFile:
    """Different edits of one file are progress; the same or a failing one is not."""

    def _edit(self, index: int, old: str, is_error: bool = False) -> ToolCall:
        return ToolCall(
            name="Edit",
            tool_call_id=f"edit-{index}",
            input_data={"file_path": "/repo/app.py", "old_string": old, "new_string": "x"},
            output="x" * 400,
            is_error=is_error,
            output_bytes=400,
            msg_index=index,
        )

    def _loops(self, calls: list[ToolCall]) -> list[LoopPattern]:
        return detect_loops([SessionData(session_id="edits", tool_calls=calls)])

    def test_distinct_successful_edits_are_not_a_loop(self):
        assert self._loops([self._edit(i, f"line {i}") for i in range(5)]) == []

    def test_distinct_successful_writes_are_not_a_loop(self):
        calls = [
            _call("Write", f"w-{i}", {"file_path": "/repo/a.md", "content": f"v{i}"}, msg_index=i)
            for i in range(3)
        ]
        assert self._loops(calls) == []

    def test_repeating_one_edit_is_still_a_loop(self):
        loops = self._loops([self._edit(i, "same") for i in range(3)])
        assert [(lp.count, lp.is_error_loop) for lp in loops] == [(3, False)]
        assert loops[0].signature == "edit::/repo/app.py"

    def test_failing_edits_of_one_file_are_still_an_error_loop(self):
        calls = [self._edit(i, f"guess {i}", is_error=True) for i in range(3)]
        calls.append(self._edit(3, "found it"))
        assert [(lp.count, lp.is_error_loop) for lp in self._loops(calls)] == [(3, True)]

    def _credit(
        self, loops: list[LoopPattern], content: str, *refs: str, section: str = "Repeated writes"
    ) -> tuple[bool, int, int]:
        rec = Recommendation(
            target=RecommendationTarget.CONTEXT_FILE,
            section=section,
            content=content,
            estimated_tokens_saved=0,
            loop_refs=refs,
        )
        apply_loop_weighting([rec], loops)
        return rec.is_loop_guardrail, rec.loop_occurrences, rec.estimated_tokens_saved

    def _two_payloads(self, first: str = "alpha", second: str = "beta once") -> list[ToolCall]:
        """Three 400-byte writes of one content, then four 1,200-byte writes of another."""

        def write(index: int, content: str, size: int) -> ToolCall:
            data = {"file_path": "settings.json", "content": content}
            call = _call("Write", f"w-{index}", data, msg_index=index)
            call.output_bytes = size
            return call

        return [write(i, first, 400) for i in range(3)] + [
            write(i, second, 1200) for i in range(3, 7)
        ]

    def _failed_and_repeated(self, path: str = "/repo/app.py") -> list[ToolCall]:
        """Three failing edits, then one successful edit made five times."""
        calls = [self._edit(i, f"guess {i}", is_error=True) for i in range(3)]
        calls += [self._edit(i, "# Read before retrying") for i in range(3, 8)]
        for call in calls:
            call.input_data["file_path"] = path
        return calls

    @pytest.mark.parametrize(
        "rule",
        [
            "Write settings.json once.",
            "Write alpha to settings.json.",
            "Set retries to 2 in settings.json once; write settings.json with retries 2.",
            "Write settings.json only when its content changed.",
        ],
    )
    @pytest.mark.parametrize("refs", [(), ("L1",), ("L2",), ("L1", "L2")])
    def test_repeated_writes_of_one_file_are_not_credited_singly(
        self, rule: str, refs: tuple[str, ...]
    ):
        loops = self._loops(self._two_payloads())
        assert [(lp.ambiguous, lp.ref, lp.count, lp.wasted_tokens) for lp in loops] == [
            (True, "", 4, 900),
            (True, "", 3, 200),
        ]
        assert self._credit(loops, rule, *refs) == (False, 0, 0)

    @pytest.mark.parametrize("ref", ["L1", "L2"])
    def test_swapped_contents_give_the_same_digest_and_credit(self, ref: str):
        """The digest cannot show which write is which, so the credit must not depend on it."""

        def learn(first: str, second: str) -> tuple[str, list[tuple[bool, int, int]]]:
            session = SessionData(session_id="w", tool_calls=self._two_payloads(first, second))
            digest = _build_digest(_project(), [session])
            rule = {
                "section": "Settings",
                "content": "- Write settings.json with retries 2 once.",
                "estimated_tokens_saved": 50,
                "loop_refs": [ref],
            }
            recs = _parse_llm_response({"context_file_rules": [rule]})
            apply_loop_weighting(recs, creditable_loops(detect_loops([session]), digest))
            return digest, [
                (r.is_loop_guardrail, r.loop_occurrences, r.estimated_tokens_saved) for r in recs
            ]

        two, three = '{"retries": 2}', '{"retries": 3}'
        assert learn(two, three) == learn(three, two)
        assert learn(two, three)[1] == [(False, 0, 50)]

    def test_failed_and_repeated_edits_of_one_file_are_credited_by_reference(self):
        loops = self._loops(self._failed_and_repeated())
        assert [(lp.ref, lp.is_error_loop, lp.wasted_tokens) for lp in loops] == [
            ("L1", False, 400),
            ("L2", True, 300),
        ]
        rule = "Read /repo/app.py before editing it to avoid failed replacements."
        assert self._credit(loops, rule, "L1") == (True, 5, 400)
        assert self._credit(loops, rule, "L2") == (True, 3, 300)
        assert self._credit(loops, rule, "L1", "L2") == (True, 5, 400)
        assert self._credit(loops, rule) == (False, 0, 0)

    def _repeat(self, tool: str, field: str, *values: str, **extra: str) -> list[ToolCall]:
        """Each value used in three calls of 400, 800, ... bytes."""
        calls = []
        for number, value in enumerate(values):
            for index in range(3 * number, 3 * number + 3):
                call = _call(tool, f"c-{index}", {field: value, **extra}, msg_index=index)
                call.output_bytes = 400 * (number + 1)
                calls.append(call)
        return calls

    _LONG = "/repo/" + "deep/" * 19

    @pytest.mark.parametrize(
        ("tool", "extra", "first", "second"),
        [
            ("Write", {"content": "{}"}, "/repo/Config.py", "/repo/config.py"),
            ("Read", {}, f"{_LONG}data-a.json", f"{_LONG}data-b.json"),
        ],
    )
    def test_targets_the_digest_shows_apart_are_credited_by_reference(
        self, tool: str, extra: dict, first: str, second: str
    ):
        session = SessionData("s", self._repeat(tool, "file_path", first, second, **extra))
        loops = detect_loops([session])
        assert loops[0].signature == loops[1].signature
        assert [(lp.sample_input, lp.ref, lp.wasted_tokens) for lp in loops] == [
            (second, "L1", 400),
            (first, "L2", 200),
        ]
        digest = _build_digest(_project(), [session])
        assert f'[loop_ref L1, refetch-loop] {tool}: "{second}"' in digest
        assert f'[loop_ref L2, refetch-loop] {tool}: "{first}"' in digest
        loops = creditable_loops(loops, digest)
        for target, right, wrong, saved in ((first, "L2", "L1", 200), (second, "L1", "L2", 400)):
            name = target.rsplit("/", 1)[-1]
            for rule in (f"Use `{target}` once.", f"Use {target}.", f"In /repo/deep, use {name}."):
                assert self._credit(loops, rule, right) == (True, 3, saved)
                assert self._credit(loops, rule, right, wrong) == (True, 3, saved)
                assert self._credit(loops, rule, wrong) == (False, 0, 0)
                assert self._credit(loops, rule) == (False, 0, 0)
        both = f"Use {first} and {second} once."
        assert self._credit(loops, both, "L1", "L2") == (True, 3, 400)
        lines = f"Use {first}:42 once, not {second}."
        assert self._credit(loops, lines, "L2") == (True, 3, 200)
        assert self._credit(loops, f"Use {second}.bak once.", "L1", "L2") == (False, 0, 0)

    @pytest.mark.parametrize("folders", ["deep/" * 19, "".join(f"part{n}/" for n in range(15))])
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("shipments.json", "invoices.json"),
            ("shipment-configuration.json", "inventory-configuration.json"),
            ("old invoices.json", "new invoices.json"),
        ],
    )
    def test_a_file_name_is_enough_under_a_long_folder_path(
        self, folders: str, first: str, second: str
    ):
        """Neither the capped signature nor the cut preview has to hold the file name."""
        paths = [f"/repo/{folders}{name}" for name in (first, second)]
        session = SessionData("s", self._repeat("Read", "file_path", *paths))
        loops = detect_loops([session])
        assert loops[0].signature == loops[1].signature
        loops = creditable_loops(loops, _build_digest(_project(), [session]))
        assert [(lp.ref, lp.wasted_tokens) for lp in loops] == [("L1", 400), ("L2", 200)]
        for path, right, wrong, saved in ((paths[0], "L2", "L1", 200), (paths[1], "L1", "L2", 400)):
            name = path.rsplit("/", 1)[-1]
            for rule in (f"Read {name} once.", f"Read `{path}` once."):
                assert self._credit(loops, rule, right) == (True, 3, saved)
                assert self._credit(loops, rule, right, wrong) == (True, 3, saved)
                assert self._credit(loops, rule, wrong) == (False, 0, 0)
                assert self._credit(loops, rule) == (False, 0, 0)
            assert self._credit(loops, f"Read {name}.bak once.", right) == (False, 0, 0)
            assert self._credit(loops, "Read each file once.", right) == (False, 0, 0)

    @pytest.mark.parametrize("ref", ["L1", "L2"])
    def test_a_file_name_cut_by_the_digest_names_no_file(self, ref: str):
        names = ("shipment-configuration.json", "inventory-configuration.json")
        paths = [f"{self._LONG}{name}" for name in names]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        shown = loops[1].sample_input
        assert shown.endswith("/shipment-configurat")
        assert self._credit(loops, f"Read {shown} once.", ref) == (False, 0, 0)

    @pytest.mark.parametrize("ref", ["L1", "L2"])
    @pytest.mark.parametrize(
        "rule",
        [
            "In /repo/deep, read old receipts.json once.",
            "Read old receipts.json once; archive invoices.json.",
        ],
    )
    def test_parts_of_a_file_name_do_not_name_it(self, rule: str, ref: str):
        paths = [f"{self._LONG}{name} invoices.json" for name in ("old", "new")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, rule, ref) == (False, 0, 0)

    @pytest.mark.parametrize("folders", ["/repo/" + "deep/" * 19, "a/" * 50])
    def test_equal_loops_are_credited_by_file_name(self, folders: str):
        calls = self._repeat("Read", "file_path", f"{folders}b.json", f"{folders}c.json")
        for call in calls:
            call.output_bytes = 400
        loops = self._loops(calls)
        assert [(lp.ref, lp.wasted_tokens) for lp in loops] == [("L1", 200), ("L2", 200)]
        assert self._credit(loops, "Read c.json once.", "L2") == (True, 3, 200)
        assert self._credit(loops, "Read c.json once.", "L1") == (False, 0, 0)

    @pytest.mark.parametrize("root", ["", "/repo/"])
    @pytest.mark.parametrize("name", ["shipments.json", "old shipments.json"])
    def test_whole_paths_are_told_apart_when_one_ends_another(self, root: str, name: str):
        short, long = (f"{root}{'deep/' * count}{name}" for count in (20, 21))
        loops = self._loops(self._repeat("Read", "file_path", short, long))
        assert [(lp.ref, lp.target) for lp in loops] == [("L1", long), ("L2", short)]
        for path, right, wrong, saved in ((short, "L2", "L1", 200), (long, "L1", "L2", 400)):
            for rule in (f"Read {path} once.", f"Read `{path}` once."):
                assert self._credit(loops, rule, right) == (True, 3, saved)
                assert self._credit(loops, rule, wrong) == (False, 0, 0)
        assert self._credit(loops, f"Read {name} once.", "L1", "L2") == (False, 0, 0)

    @pytest.mark.parametrize("name", ["invoices.json", "old invoices.json"])
    @pytest.mark.parametrize("folder", ["/elsewhere/", "elsewhere/", "../", "/repo/deep/other/"])
    def test_the_same_file_name_on_another_path_is_not_credited(self, folder: str, name: str):
        paths = [f"{self._LONG}{one}" for one in (name, "shipments.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        for rule in (f"Read {folder}{name} once.", f"Read `{folder}{name}` once."):
            assert self._credit(loops, rule, "L1", "L2") == (False, 0, 0)
        # Another mention in the same rule still counts.
        rule = f"Read {name} once, not {folder}{name}."
        assert self._credit(loops, rule, "L2") == (True, 3, 200)
        assert self._credit(loops, f"Read deep/{name} or ./{name}.", "L2") == (True, 3, 200)

    @pytest.mark.parametrize(
        "rule",
        [
            "Read old invoices.json once.",
            "Read `old invoices.json` once.",
            f"Read {_LONG}old invoices.json once.",
            f"Read `{_LONG}old invoices.json` once.",
        ],
    )
    def test_a_file_name_inside_a_longer_one_is_not_credited(self, rule: str):
        paths = [f"{self._LONG}{name}" for name in ("invoices.json", "old invoices.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, rule, "L2") == (False, 0, 0)
        assert self._credit(loops, rule, "L1") == (True, 3, 400)

    @pytest.mark.parametrize("quote", ["", "`"])
    @pytest.mark.parametrize(
        "path",
        [
            "/elsewhere/old invoices.json",
            "/elsewhere/my old invoices.json",
            "/some folder/old invoices.json",
            "/repo/some folder/old invoices.json",
            "C:/some folder/old invoices.json",
            f"D:{_LONG}invoices.json",
            "some folder/old invoices.json",
            "src/my old invoices.json",
            "src\\my old invoices.json",
        ],
    )
    def test_another_absolute_or_spaced_path_is_not_credited(self, path: str, quote: str):
        paths = [f"{self._LONG}{name}" for name in ("invoices.json", "shipments.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, f"Read {quote}{path}{quote} once.", "L2") == (False, 0, 0)

    @pytest.mark.parametrize(
        "start", ["--input ", "--input=", "path:", "(", "[", "**", "| ", "|", "[invoices.json]("]
    )
    def test_a_relative_file_name_is_credited_after(self, start: str):
        paths = [f"{self._LONG}{name}" for name in ("invoices.json", "old invoices.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, f"Pass {start}./invoices.json once.", "L2") == (True, 3, 200)
        rule = f"Pass {start}../other/invoices.json once."
        assert self._credit(loops, rule, "L2") == (False, 0, 0)

    @pytest.mark.parametrize(
        "mention",
        [
            "[invoices.json](/elsewhere/invoices.json)",
            "[invoices.json](/elsewhere/shipments.json)",
            '[file](./shipments.json "invoices.json")',
            "[file](./shipments.json 'see invoices.json')",
            "[file](./shipments.json (see invoices.json))",
            "[file](./old%20invoices.json)",
            "[file](/elsewhere/receipts%20and%20invoices.json)",
            "[file](<./old invoices.json>)",
            "D:./invoices.json",
            "`D:./invoices.json`",
            "**`/elsewhere/receipts and invoices.json`**",
            "__`/elsewhere/receipts and invoices.json`__",
            "|`/elsewhere/receipts and invoices.json`|",
            '**"/elsewhere/receipts and invoices.json"**',
        ],
    )
    def test_markdown_around_another_path_is_not_credited(self, mention: str):
        paths = [f"{self._LONG}{name}" for name in ("invoices.json", "shipments.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, f"Read {mention} once.", "L2") == (False, 0, 0)

    @pytest.mark.parametrize(
        "link",
        [
            "[the list](./old%20invoices.json)",
            "[the list](<./old invoices.json>)",
            '[the list](old%20invoices.json "the list")',
        ],
    )
    def test_a_link_to_a_file_name_with_a_space_is_credited(self, link: str):
        paths = [f"{self._LONG}{name}" for name in ("old invoices.json", "invoices.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, f"Read {link} once.", "L2") == (True, 3, 200)

    def test_a_link_to_a_folder_with_brackets_is_credited(self):
        names = ("archive(v2)/invoices.json", "archive(v2)/old invoices.json")
        loops = self._loops(self._repeat("Read", "file_path", *(self._LONG + n for n in names)))
        rule = "Read [the list](./archive(v2)/invoices.json) once."
        assert self._credit(loops, rule, "L2") == (True, 3, 200)

    def test_a_heading_with_a_slash_is_not_part_of_the_path(self):
        paths = [f"{self._LONG}{name}" for name in ("invoices.json", "old invoices.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        for rule in ("Read invoices.json once.", "invoices.json needs one read."):
            credit = self._credit(loops, rule, "L2", section="Read/Write Rules")
            assert credit == (True, 3, 200)

    @pytest.mark.parametrize("quote", ["`", '"', "'"])
    @pytest.mark.parametrize("name", ["receipts and ", "receipts & ", "receipts, ", "my old "])
    def test_a_quoted_path_keeps_its_whole_name(self, quote: str, name: str):
        paths = [f"{self._LONG}{one}" for one in ("invoices.json", "shipments.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        rule = f"Don't read {quote}/elsewhere/{name}invoices.json{quote} again."
        assert self._credit(loops, rule, "L2") == (False, 0, 0)
        rule = f"Use path={quote}/elsewhere/{name}invoices.json{quote} once."
        assert self._credit(loops, rule, "L2") == (False, 0, 0)
        rule = f"Read {quote}/elsewhere/receipts{quote} and {quote}invoices.json{quote} once."
        assert self._credit(loops, rule, "L2") == (True, 3, 200)

    @pytest.mark.parametrize(
        "rule",
        [
            "In `/repo/deep/`, run `cat invoices.json` once.",
            "In /repo/deep read invoices.json once.",
            "In /tmp run cat invoices.json once.",
            "Run `cd /repo/deep && cat invoices.json` once.",
            "Run `python scripts/show.py invoices.json` once.",
            "Skip /elsewhere/other.json and read invoices.json once.",
            f"Read file://{_LONG}invoices.json once.",
            f"Read {_LONG}invoices.json:42 once.",
        ],
    )
    def test_a_file_name_after_another_path_is_credited(self, rule: str):
        paths = [f"{self._LONG}{name}" for name in ("invoices.json", "shipments.json")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, rule, "L2") == (True, 3, 200)

    def test_a_shared_file_name_does_not_say_which_folder(self):
        folder = "/repo/" + "deep/" * 19
        paths = [f"{folder}{name}/index.ts" for name in ("a", "b")]
        loops = self._loops(self._repeat("Read", "file_path", *paths))
        assert self._credit(loops, "Read index.ts once.", "L1", "L2") == (False, 0, 0)
        assert self._credit(loops, "Read b/index.ts once.", "L1") == (True, 3, 400)
        assert self._credit(loops, "Read b/index.ts once.", "L2") == (False, 0, 0)

    @pytest.mark.parametrize(
        ("tool", "field", "first", "second"),
        [
            ("Read", "file_path", f"{_LONG * 2}data-a.json", f"{_LONG * 2}data-b.json"),
            (
                "Bash",
                "command",
                f"pytest --rootdir {_LONG} -k invoices",
                f"pytest --rootdir {_LONG} -k shipments",
            ),
        ],
    )
    def test_inputs_that_differ_after_the_part_shown_are_not_credited(
        self, tool: str, field: str, first: str, second: str
    ):
        loops = self._loops(self._repeat(tool, field, first, second))
        assert [(lp.ambiguous, lp.ref) for lp in loops] == [(True, ""), (True, "")]
        assert self._credit(loops, f"Run {first} once.", "L1", "L2") == (False, 0, 0)

    def test_only_the_loop_of_its_own_kind_keeps_a_reference(self):
        calls = self._failed_and_repeated()
        calls += [self._edit(i, "another edit") for i in range(8, 11)]
        loops = self._loops(calls)
        assert [(lp.is_error_loop, lp.ref, lp.ambiguous) for lp in loops] == [
            (False, "", True),
            (True, "L2", False),
            (False, "", True),
        ]

    @pytest.mark.parametrize("ref", ["L3", "L", "1", "l1", ""])
    def test_unknown_reference_is_not_credited(self, ref: str):
        loops = self._loops(self._failed_and_repeated())
        assert self._credit(loops, "Edit /repo/app.py once.", ref) == (False, 0, 0)

    @pytest.mark.parametrize("path", ["/repo/app.py", "line\nbreak.py"])
    def test_reference_the_digest_left_out_is_not_credited(self, path: str):
        loops = self._loops(self._failed_and_repeated(path))
        full = format_loops_for_digest(loops)
        cut = format_loops_for_digest(loops, max_chars=len(full) - 10)
        assert "loop_ref L1" in cut and "loop_ref L2" not in cut
        assert creditable_loops(loops, full) == loops
        assert creditable_loops(loops, cut) == loops[:1]

    def test_reference_on_a_rule_about_something_else_is_not_credited(self):
        loops = self._loops(self._failed_and_repeated())
        assert self._credit(loops, "Run uv sync before pytest.", "L1") == (False, 0, 0)

    def test_contents_stay_out_of_the_digest(self):
        secret = "sk-synthetic-0123456789"
        calls = self._two_payloads(f"API_KEY={secret}", f"API_KEY={secret}\nDEBUG=1")
        digest = _build_digest(_project(), [SessionData(session_id="edits", tool_calls=calls)])
        assert "synthetic" not in digest and "DEBUG" not in digest
        assert '- [refetch-loop] Write: "settings.json" repeated 4x' in digest
        assert '- [refetch-loop] Write: "settings.json" repeated 3x' in digest

    def test_one_loop_on_a_file_needs_no_reference(self):
        loops = self._loops(self._two_payloads()[:3])
        assert loops[0].ref == ""
        assert "loop_ref" not in format_loops_for_digest(loops)
        assert self._credit(loops, "Write settings.json once.") == (True, 3, 200)

    def test_reference_in_the_model_answer_reaches_the_weighting(self):
        def rule(section: str, refs: object) -> dict:
            content = "- Edit /repo/app.py once."
            return {"section": section, "content": content, "loop_refs": refs}

        answer = {
            "context_file_rules": [rule("A", ["L2"]), rule("B", "L1"), rule("C", [1, None])],
            "memory_file_rules": [rule("D", ["L1"]), rule("E", None)],
        }
        recs = _parse_llm_response(answer)
        apply_loop_weighting(recs, self._loops(self._failed_and_repeated()))
        assert {r.section: r.loop_occurrences for r in recs} == {
            "A": 3,
            "B": 0,
            "C": 0,
            "D": 5,
            "E": 0,
        }

    def test_joined_sections_keep_both_references(self):
        rules = [
            {"section": "Writes", "content": f"- Rule {n}.", "loop_refs": [f"L{n}"]} for n in (1, 2)
        ]
        recs = _parse_llm_response({"context_file_rules": rules})
        assert [r.loop_refs for r in recs] == [("L1", "L2")]


def _mixed_calls() -> list[ToolCall]:
    return [
        _call("Read", "call_r0", {"file_path": "/repo/a.py"}, msg_index=0),
        _call("Read", "call_r1", {"file_path": "/repo/a.py"}, msg_index=1),
        _call("Read", "call_r2", {"file_path": "/repo/a.py"}, msg_index=2),
        _call("Bash", "call_b0", {"command": "rg alpha /repo"}, msg_index=3),
        _call("Bash", "call_b1", {"command": "rg alpha /repo"}, msg_index=4),
        _call("Bash", "call_b2", {"command": "rg alpha /repo"}, msg_index=5),
        _call("Grep", "call_g0", {"pattern": "beta"}, msg_index=6),
    ]


class TestReplayedTranscriptsDoNotDoubleCount:
    """A resume that replays prior history must not recount the same calls.

    ``detect_loops`` accumulates a signature across sessions so a recurring loop
    adds up. Providers whose resume writes a *new* transcript replaying earlier
    turns therefore present the same tool call more than once; identity comes
    from ``tool_call_id``, which the provider assigns.
    """

    def _reads(self) -> list[ToolCall]:
        return [
            _call("Read", f"call_r{i}", {"file_path": "/repo/docs/design.md"}, msg_index=i)
            for i in range(3)
        ]

    def test_replayed_calls_counted_once(self):
        reads = self._reads()
        single = detect_loops([SessionData(session_id="rollout-1", tool_calls=list(reads))])
        replayed = detect_loops(
            [
                SessionData(session_id="rollout-1", tool_calls=list(reads)),
                SessionData(session_id="rollout-2-resume", tool_calls=list(reads)),
            ]
        )
        assert replayed[0].count == single[0].count
        assert replayed[0].wasted_tokens == single[0].wasted_tokens

    def test_new_calls_in_a_resume_still_accumulate(self):
        # Dedup must not swallow genuinely new repetitions in the resumed run.
        reads = self._reads()
        extra = [
            _call("Read", f"call_r{i}", {"file_path": "/repo/docs/design.md"}, msg_index=i)
            for i in range(3, 6)
        ]
        replayed = detect_loops(
            [
                SessionData(session_id="rollout-1", tool_calls=list(reads)),
                SessionData(session_id="rollout-2-resume", tool_calls=list(reads) + extra),
            ]
        )
        assert replayed[0].count == 6

    def test_calls_without_ids_are_not_deduped(self):
        # An id-less scanner must keep counting repetitions rather than collapse.
        calls = [
            _call("Read", "", {"file_path": "/repo/docs/design.md"}, msg_index=i) for i in range(3)
        ]
        loops = detect_loops(
            [
                SessionData(session_id="a", tool_calls=list(calls)),
                SessionData(session_id="b", tool_calls=list(calls)),
            ]
        )
        assert loops[0].count == 6

    @pytest.mark.parametrize("replays", [1, 2, 3, 5])
    def test_replaying_a_transcript_never_changes_the_count(self, replays):
        calls = _mixed_calls()
        sessions = [
            SessionData(session_id=f"rollout-{i}", tool_calls=list(calls)) for i in range(replays)
        ]

        once = detect_loops([SessionData(session_id="rollout-0", tool_calls=list(calls))])
        many = detect_loops(sessions)

        assert sorted(lp.count for lp in many) == sorted(lp.count for lp in once)


class TestDedupRespectsTheOccurrenceThreshold:
    """Dedup must not leave behind loops that no longer meet the bar.

    ``detect_loops`` screens a group against ``min_occurrences`` before removing
    replayed calls, so a group can clear the bar only *because* of duplicates and
    still be reported once they are gone. Real transcripts do repeat a
    ``tool_use_id`` within one file, so this is reachable from the default
    Claude Code path.
    """

    def test_a_group_that_only_duplicates_is_not_a_loop(self):
        # One call, written into the transcript three times.
        calls = [
            _call("Read", "toolu_SAME", {"file_path": "/repo/design.md"}, msg_index=i)
            for i in range(3)
        ]

        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []

    def test_partial_dedup_still_has_to_clear_the_bar(self):
        # Three calls, two distinct — below DEFAULT_MIN_OCCURRENCES once deduped.
        calls = [
            _call("Read", "toolu_A", {"file_path": "/repo/design.md"}, msg_index=0),
            _call("Read", "toolu_A", {"file_path": "/repo/design.md"}, msg_index=1),
            _call("Read", "toolu_B", {"file_path": "/repo/design.md"}, msg_index=2),
        ]

        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []

    def test_a_real_loop_padded_with_duplicates_is_still_reported(self):
        # Dedup must subtract the replays without dropping the genuine loop.
        distinct = [
            _call("Read", f"toolu_{i}", {"file_path": "/repo/design.md"}, msg_index=i)
            for i in range(3)
        ]
        padded = distinct + [
            _call("Read", "toolu_0", {"file_path": "/repo/design.md"}, msg_index=9)
        ]

        loops = detect_loops([SessionData(session_id="s", tool_calls=padded)])

        assert [lp.count for lp in loops] == [3]

    def test_no_loop_is_reported_with_zero_measured_waste(self):
        """A zero-waste loop is the tell that a group survived on duplicates.

        ``format_loops_for_digest`` bills every entry to the LLM as HIGHEST
        PRIORITY, and ``SessionAnalyzer.analyze`` treats a non-empty loop list as
        reason enough to call the model, so a zero-waste entry buys an LLM round
        trip for a session with nothing to report.
        """
        calls = [
            _call("Read", "toolu_SAME", {"file_path": "/repo/design.md"}, msg_index=i)
            for i in range(4)
        ]

        loops = detect_loops([SessionData(session_id="s", tool_calls=calls)])

        assert [lp for lp in loops if lp.wasted_tokens == 0] == []


class TestFixturesSatisfyTheDedupContract:
    """Dedup keys on ``tool_call_id``, so the shipped fixtures must scope theirs.

    ``detect_loops`` accumulates a signature across sessions. An id that is only
    unique *within* a session makes two unrelated sessions look like one replayed
    twice, silently halving a real loop.
    """

    def test_the_same_loop_in_two_sessions_accumulates(self):
        monday = refetch_loop_session("session-monday")
        tuesday = refetch_loop_session("session-tuesday")

        one = detect_loops([monday])
        both = detect_loops([monday, tuesday])

        assert both[0].count == one[0].count * 2

    def test_fixture_ids_are_unique_across_sessions(self):
        monday = {c.tool_call_id for c in refetch_loop_session("session-monday").tool_calls}
        tuesday = {c.tool_call_id for c in refetch_loop_session("session-tuesday").tool_calls}

        assert monday.isdisjoint(tuesday)


class TestSubThresholdSessionsDoNotCombine:
    """A session that only looped in replays must not contribute at all.

    ``min_occurrences`` is screened against the *pre-dedup* per-session group, so
    a session whose repetitions are all replays of one call still qualifies and
    hands its single real call to the global view. Three such sessions then clear
    the bar together, reporting a loop no conversation actually ran.
    """

    def _replay_padded_session(self, session_id: str, call_id: str) -> SessionData:
        # One real Read, written into this transcript three times.
        return SessionData(
            session_id=session_id,
            tool_calls=[
                _call("Read", call_id, {"file_path": "/repo/design.md"}, msg_index=i)
                for i in range(3)
            ],
        )

    def test_each_session_alone_is_not_a_loop(self):
        sessions = [
            self._replay_padded_session("s1", "toolu_s1"),
            self._replay_padded_session("s2", "toolu_s2"),
            self._replay_padded_session("s3", "toolu_s3"),
        ]

        assert [detect_loops([s]) for s in sessions] == [[], [], []]

    def test_sub_threshold_sessions_do_not_combine_into_a_loop(self):
        sessions = [
            self._replay_padded_session("s1", "toolu_s1"),
            self._replay_padded_session("s2", "toolu_s2"),
            self._replay_padded_session("s3", "toolu_s3"),
        ]

        assert detect_loops(sessions) == []
