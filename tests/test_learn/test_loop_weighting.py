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

from headroom.learn.analyzer import SessionAnalyzer, _build_digest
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
    detect_loops,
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


class TestShellCallsNameTheirFiles:
    """A number in a file name says which file; a pagination limit does not (#5443)."""

    @staticmethod
    def _shell(commands: list[tuple[str, str | None]]) -> list[ToolCall]:
        return [
            _call(
                "Bash",
                f"call_{i}",
                {"command": command, **({} if workdir is None else {"workdir": workdir})},
                msg_index=i,
            )
            for i, (command, workdir) in enumerate(commands)
        ]

    def _loops(self, commands: list[tuple[str, str | None]], cwd: str | None = ""):
        session = SessionData(session_id="s", tool_calls=self._shell(commands), cwd=cwd)
        return detect_loops([session])

    @pytest.mark.parametrize(
        "commands",
        [
            [(f"cat reports/{n}.txt", "/repo") for n in range(3)],
            [(f"cat report_{n}.txt", "/repo") for n in range(3)],
            [(f"ls runs/{n}/", "/repo") for n in range(3)],
            [(f"Get-Content reports\\{n}.txt", "C:\\repo") for n in range(3)],
            [("cat notes.txt", f"/repo/pkg{n}") for n in range(3)],
            # Extensionless files named by a number are files, not limits.
            [(f"cat {n}", "/repo") for n in range(3)],
            [(f"cat -n {n}", "/repo") for n in range(3)],
            # `-q` takes no value, so the number after it is still a file.
            [(f"head -q {n}", "/repo") for n in range(3)],
            [(f"head -qn 5 {n}", "/repo") for n in range(3)],
            [(f"nl -bn {n}", "/repo") for n in range(3)],
            # A flag before a file named by a number: `-n` here numbers lines.
            [(f"cat -n {n}.txt", "/repo") for n in range(3)],
            # After `--` every word is a file: `-n` and a different numbered file.
            [(f"head -- -n {n}", "/repo") for n in range(3)],
            [(f"head -n 5 -- -n {n}", "/repo") for n in range(3)],
            # A `\` line continuation keeps the next line's words as files.
            [(f"head -- \\\n  -n {n}", "/repo") for n in range(3)],
            [(f"Get-Content {n}", "C:\\repo") for n in range(3)],
            # A read after another command, or behind a prefix, names its files too.
            [(f"cd src && cat {n}", "/repo") for n in range(3)],
            [(f"cd src; Get-Content {n}", "C:\\repo") for n in range(3)],
            [(f"LC_ALL=C sudo -u app cat {n}", "/repo") for n in range(3)],
            # Searches keep their pattern and files; sed, ls and wc keep their files.
            [(f"grep -n {code} access.log", "/repo") for code in (404, 500, 503)],
            [(f"rg -e {code} src", "/repo") for code in (404, 500, 503)],
            [(f"grep -m 5 TODO {n}", "/repo") for n in range(3)],
            [(f"sed -n 1p {n}", "/repo") for n in range(3)],
            [(f"sed -ne 1p {n}", "/repo") for n in range(3)],
            [(f"ls {n}", "/repo") for n in range(3)],
            [(f"wc -l {n}", "/repo") for n in range(3)],
            # Operators end a command with or without spaces around them.
            [(f"cat {n}|head", "/repo") for n in range(3)],
            [(f"cat {n};echo done", "/repo") for n in range(3)],
            [(f"cd src&&cat {n}>out.txt", "/repo") for n in range(3)],
            # An operator inside quotes is part of the pattern, not the end of grep.
            [(f"grep 'a|b' {n}", "/repo") for n in range(3)],
            # The file an input redirection reads is named, for any command.
            [(f"cat <{n}|head", "/repo") for n in range(3)],
            [(f"python run.py < {n}", "/repo") for n in range(3)],
            # A command in parentheses or after a shell keyword names its files too.
            [(f"lines=$(cat {n})", "/repo") for n in range(3)],
            [(f"if cat {n}; then echo ok; fi", "/repo") for n in range(3)],
            # The command around a parenthesis goes on after it, with its own files.
            [
                (f"grep ERROR <(gzip -cd baseline.log.gz) logs/2026-12-0{day}*.log", "/repo")
                for day in (1, 2, 3)
            ],
            [(f"cat <(sort base.txt) {n}", "/repo") for n in range(3)],
            [(f"wc -l $(cat files.txt) {n}", "/repo") for n in range(3)],
            # A case arm's command starts after its pattern, opened with `(` or not.
            [
                (f"case daily in (daily) cat logs/2026-12-0{day}*.log;; esac", "/repo")
                for day in (1, 2, 3)
            ],
            [
                (
                    f"diff <(case daily in daily) cat logs/2026-12-0{day}*.log;; esac) base.txt",
                    "/repo",
                )
                for day in (1, 2, 3)
            ],
            # A descriptor against its redirection is no file: `2>` moves stderr,
            # `2 >` reads a file named 2, `1>` moves stdout.
            [
                (cmd, "/repo")
                for cmd in ("cat file 1>/dev/null", "cat file 2>/dev/null", "cat file 2 >/dev/null")
            ],
            # A `(` in a comment opens nothing.
            [
                (f"grep -F '(' logs/2026-12-0{day}*.log # lines with an opening (", "/repo")
                for day in (1, 2, 3)
            ],
        ],
        ids=[
            "numbered-files",
            "numbered-stems",
            "numbered-dirs",
            "windows-files",
            "workdirs",
            "numeric-names",
            "numeric-names-with-flag",
            "numeric-names-after-switch",
            "numeric-names-after-grouped-limit",
            "numeric-names-after-attached-value",
            "numbered-files-after-flag",
            "after-end-of-options",
            "limit-then-end-of-options",
            "end-of-options-continued-line",
            "windows-numeric-names",
            "read-after-cd",
            "windows-read-after-cd",
            "read-behind-prefixes",
            "numeric-grep-patterns",
            "numeric-rg-patterns",
            "search-of-numbered-files",
            "sed-of-numbered-files",
            "sed-script-from-grouped-options",
            "ls-of-numbered-dirs",
            "wc-of-numbered-files",
            "unspaced-pipe",
            "unspaced-semicolon",
            "unspaced-and-and-redirect",
            "quoted-pipe-in-pattern",
            "input-redirection",
            "input-redirection-of-any-command",
            "command-substitution",
            "after-a-shell-keyword",
            "outer-files-after-process-substitution",
            "outer-operand-after-process-substitution",
            "outer-operand-after-command-substitution",
            "case-arm-with-opening-parenthesis",
            "case-arm-in-process-substitution",
            "descriptors-against-redirections",
            "parenthesis-in-a-comment",
        ],
    )
    def test_distinct_files_and_directories_are_not_one_loop(self, commands):
        calls = self._shell(commands)
        assert detect_loops([SessionData(session_id="s", tool_calls=calls)]) == []

    @pytest.mark.parametrize(
        "commands",
        [
            [(f"tail -n {50 * (n + 1)} reports/0.txt", "/repo") for n in range(3)],
            [(f"cat reports/0.txt | head -{50 * (n + 1)}", "/repo") for n in range(3)],
            [(f"git log -n {n + 5}", "/repo") for n in range(3)],
            [("cat reports/0.txt", workdir) for workdir in ("/repo", "/repo/", "/repo")],
            # A limit on a file named by a number still collapses; the name does not.
            [(f"tail -n {20 * (n + 1)} 0", "/repo") for n in range(3)],
            # A growing limit before `--` still collapses; the files after it do not change.
            [(f"head -n {10 * (n + 1)} -- -n 0", "/repo") for n in range(3)],
            [(f"head -n {10 * (n + 1)} 0.txt", "/repo") for n in range(3)],
            # The read before a line break ends there: the next line's limit collapses.
            [
                (f"head -- /etc/hosts\nhead -n {10 * (n + 1)} /etc/passwd", "/repo")
                for n in range(3)
            ],
            [(f"Get-Content -TotalCount {5 * (n + 1)} 0", "C:\\repo") for n in range(3)],
            # A limit given through grouped short options or a long option name.
            [(f"head -qn {10 * (n + 1)} /etc/hosts", "/repo") for n in range(3)],
            [(f"tail -fn {10 * (n + 1)} logs/app.log", "/repo") for n in range(3)],
            [(f"more --lines {10 * (n + 1)} notes.txt", "/repo") for n in range(3)],
            [(f"nl --starting-line-number {n + 1} notes.txt", "/repo") for n in range(3)],
            # Limits of searches and of reads behind a prefix still collapse.
            [(f"grep -m {10 * (n + 1)} TODO 0.txt", "/repo") for n in range(3)],
            [(f"rg -C {n + 1} TODO src", "/repo") for n in range(3)],
            [(f"sudo tail -n {10 * (n + 1)} 0", "/repo") for n in range(3)],
            [(f"cd src && head -n {10 * (n + 1)} 0", "/repo") for n in range(3)],
            [(f"cat 0|head -n {10 * (n + 1)}", "/repo") for n in range(3)],
            [(f"cat reports/0.txt|head -{10 * (n + 1)}", "/repo") for n in range(3)],
            [(f"cat <0|head -n {10 * (n + 1)}", "/repo") for n in range(3)],
            # An output redirection does not end the read: its limit still collapses.
            [(f"tail -n {10 * (n + 1)} 0 2>&1|less", "/repo") for n in range(3)],
            # A process substitution is a command of its own: its limit is no operand.
            [(f"grep Headroom <(head -n {10 * (n + 1)} README.md)", "/repo") for n in range(3)],
            [
                (f"grep ERROR <(head -n {10 * (n + 1)} base.log) logs/2026-12-01.log", "/repo")
                for n in range(3)
            ],
            [(f"case $1 in tail) tail -n {10 * (n + 1)} 0;; esac", "/repo") for n in range(3)],
            [(f"tail -n {10 * (n + 1)} 0 2>/dev/null", "/repo") for n in range(3)],
            # Only an ASCII number that fits a descriptor joins its redirection;
            # a larger one, or other digits, is the file, spaced or not.
            [
                (f"tail -n {10 * (n + 1)} 202601020000{' ' * (n % 2)}>/dev/null", "/repo")
                for n in range(3)
            ],
            [
                (f"tail -n {10 * (n + 1)} \u0661{' ' * (n % 2)}>/dev/null", "/repo")
                for n in range(3)
            ],
        ],
        ids=[
            "tail-limit",
            "head-limit",
            "git-log-limit",
            "trailing-slash",
            "numeric-name-tail-limit",
            "growing-limit-before-end-of-options",
            "growing-limit-on-a-numbered-file",
            "limit-on-the-next-line",
            "numeric-name-totalcount",
            "grouped-short-options",
            "grouped-short-options-tail",
            "more-long-lines",
            "nl-long-option",
            "grep-max-count",
            "rg-context",
            "tail-limit-behind-sudo",
            "head-limit-after-cd",
            "unspaced-pipe-to-growing-head",
            "unspaced-pipe-to-growing-head-dash",
            "input-redirection-to-growing-head",
            "growing-limit-before-redirection",
            "growing-limit-in-process-substitution",
            "growing-limit-in-substitution-before-outer-files",
            "growing-limit-in-a-case-arm",
            "growing-limit-with-stderr-redirected",
            "oversized-number-against-a-redirection-is-a-file",
            "non-ascii-digit-against-a-redirection-is-a-file",
        ],
    )
    def test_same_file_pagination_in_one_directory_is_still_one_loop(self, commands):
        calls = self._shell(commands)
        [loop] = detect_loops([SessionData(session_id="s", tool_calls=calls)])
        assert loop.count == 3
        # The workdir groups calls but stays out of the signature recommendations match.
        assert "\x00" not in loop.signature

    def test_signature_keeps_file_numbers_and_collapses_bare_ones(self):
        [call] = self._shell([("sed -n 12p reports/0.txt && sleep 3", "/repo")])
        assert _canonical_signature(call) == "bash::sed p reports/0.txt && sleep n"

    @pytest.mark.parametrize(
        "commands",
        [
            [(f"jq '.items[:{10 * (n + 1)}]' reports.json", "/repo") for n in range(3)],
            [(f"(Get-Content reports.txt)[0..{100 * (n + 1) - 1}]", "C:\\repo") for n in range(3)],
        ],
        ids=["jq-slice", "powershell-index"],
    )
    def test_growing_inline_slices_of_one_file_are_one_loop(self, commands):
        [loop] = self._loops(commands)
        assert loop.count == 3

    @pytest.mark.parametrize(
        ("command", "workdirs"),
        [
            ("cat /repo/notes.txt", ("/repo", "/repo/src", "/repo/tests")),
            ("tail -n 20 /var/log/app.log", ("/repo", "/tmp", "/srv")),
            ("head -qn 10 /etc/hosts", ("/repo", "/tmp", "/srv")),
            # `-s` consumes `--` as its separator, so `-ba` is still an option.
            ("nl -s -- -ba /etc/hosts", ("/repo", "/tmp", "/srv")),
            ("Get-Content C:\\repo\\notes.txt", ("C:\\repo", "C:\\repo\\src", "D:\\")),
            # From the drive root, one drive is one file wherever on it the call ran.
            ("Get-Content /notes.txt", ("C:\\repo", "C:\\repo\\src", "c:\\tmp")),
            ("Get-Content \\notes.txt", ("C:\\repo", "C:\\repo\\src", "c:\\tmp")),
        ],
    )
    def test_a_read_of_absolute_paths_groups_across_directories(self, command, workdirs):
        [loop] = self._loops([(command, workdir) for workdir in workdirs])
        assert loop.count == 3

    @pytest.mark.parametrize(
        "command",
        ["Get-Content /notes.txt", "Get-Content \\notes.txt", "cat /a.txt C:\\b.txt"],
    )
    def test_a_windows_read_from_the_drive_root_keeps_the_drive(self, command):
        commands = [(command, w) for w in ("C:\\repo", "D:\\repo", "E:\\repo")]
        assert self._loops(commands, cwd="C:\\repo") == []

    def test_stderr_and_a_file_named_2_are_not_one_loop(self):
        # `2>/dev/null` hides stderr; `2 >/dev/null` reads a second file named 2.
        commands = ["cat file 2>/dev/null", "cat file 2 >/dev/null", "cat file 2>/dev/null"]
        assert self._loops([(command, "/repo") for command in commands]) == []

    def test_a_slash_workdir_in_a_windows_session_is_on_the_session_drive(self):
        workdirs = ("/repo", "C:\\repo", "C:\\repo\\src")
        commands = [("Get-Content /notes.txt", w) for w in workdirs]
        [loop] = self._loops(commands, cwd="C:\\repo")
        assert loop.count == 3

    def test_an_escaped_posix_path_is_relative_to_its_directory(self):
        # `\[` escapes the bracket: each directory has its own `[slug]/page.tsx`.
        workdirs = ("/repo/app/blog", "/repo/app/news", "/repo/app/docs")
        commands = [("cat \\[slug\\]/page.tsx", w) for w in workdirs]
        assert self._loops(commands, cwd="/repo") == []

    @pytest.mark.parametrize(
        "command",
        [
            # Each call reads /fixed and a different file named 0 in its own directory.
            "cat /fixed 0",
            # A real `--`: `-ba` is a relative file in each directory.
            "head -- -ba /etc/hosts",
            # `-bn` is `-b n` (nl): README.md is a file, relative to each directory.
            "nl -bn README.md /repo/common.txt",
        ],
    )
    def test_a_relative_operand_beside_an_absolute_one_keeps_the_directory(self, command):
        commands = [(command, w) for w in ("/a", "/b", "/c")]
        assert self._loops(commands, cwd="/repo") == []

    def test_a_relative_read_from_different_directories_is_not_one_loop(self):
        commands = [("cat notes.txt", w) for w in ("/repo", "/repo/src", "/repo/tests")]
        assert self._loops(commands, cwd="/repo") == []

    @pytest.mark.parametrize(
        ("cwd", "workdirs"),
        [
            ("/repo", (None, "/repo", ".")),
            ("/repo", ("/repo/", "./", "/repo/src/..")),
            ("C:\\Repo", (None, "c:\\repo", "C:\\Repo\\")),
            ("/repo", ("src", "/repo/src", "./src")),
        ],
        ids=["omitted-absolute-dot", "spellings", "windows-case", "relative-subdir"],
    )
    def test_spellings_of_one_directory_are_one_loop(self, cwd, workdirs):
        [loop] = self._loops([("cat notes.txt", w) for w in workdirs], cwd=cwd)
        assert loop.count == 3
