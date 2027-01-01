"""Tests for headroom.learn.verbosity — behavioral signal extraction."""

from __future__ import annotations

import json
from pathlib import Path

from headroom.learn.verbosity import (
    VerbosityProfile,
    VerbositySignals,
    _parse_session,
    analyze,
    extract_signals,
    recommend_level,
)


def _write_session(tmp_path: Path, name: str, lines: list[dict]) -> Path:
    p = tmp_path / f"{name}.jsonl"
    p.write_text("\n".join(json.dumps(line) for line in lines))
    return p


def _assistant(
    text: str,
    *,
    ts: str,
    out_tokens: int = 100,
    model: str = "claude-opus-4-8",
    in_tokens: int = 5000,
) -> dict:
    return {
        "type": "assistant",
        "timestamp": ts,
        "message": {
            "model": model,
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": in_tokens, "output_tokens": out_tokens},
        },
    }


def _user(text: str, *, ts: str) -> dict:
    return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": text}}


def _tool_result(*, ts: str, content: str = "ok") -> dict:
    return {
        "type": "user",
        "timestamp": ts,
        "message": {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}],
        },
    }


def _empty_assistant(*, ts: str) -> dict:
    """A pure tool_use assistant turn with no text and no output tokens.

    `_parse_session` creates no `_Response` for it (words == 0 and out_tok == 0).
    """
    return {
        "type": "assistant",
        "timestamp": ts,
        "message": {
            "model": "claude-opus-4-8",
            "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}],
            "usage": {"input_tokens": 100, "output_tokens": 0},
        },
    }


def _reply_lines(
    message_id: str, blocks: list[dict], *, ts: list[str], out_tokens: int, in_tokens: int = 5000
) -> list[dict]:
    """One reply as Claude Code stores it: a line per content block, same id and usage."""
    return [
        {
            "type": "assistant",
            "timestamp": stamp,
            "message": {
                "id": message_id,
                "model": "claude-opus-4-8",
                "content": [block],
                "usage": {"input_tokens": in_tokens, "output_tokens": out_tokens},
            },
        }
        for block, stamp in zip(blocks, ts, strict=True)
    ]


LONG = " ".join(["word"] * 400)  # well above the long-output floor


class TestSignalExtraction:
    def test_interrupt_counted(self, tmp_path):
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("do a thing", ts="2026-01-01T00:00:00Z"),
                _assistant(LONG, ts="2026-01-01T00:00:10Z"),
                _user("[Request interrupted by user]", ts="2026-01-01T00:00:12Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert sig.interrupts == 1
        assert sig.human_msgs == 1  # the initial ask

    def test_fast_skip_detected_length_adaptive(self, tmp_path):
        # 400-word answer needs ~96s to read; reply after 5s = fast skip.
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("explain", ts="2026-01-01T00:00:00Z"),
                _assistant(LONG, ts="2026-01-01T00:00:00Z"),
                _user("ok next", ts="2026-01-01T00:00:05Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert sig.skip_eligible == 1
        assert sig.fast_skips == 1

    def test_slow_reply_is_not_a_skip(self, tmp_path):
        # Reply 120s after a 400-word answer (>read time) = read, not skipped.
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("explain", ts="2026-01-01T00:00:00Z"),
                _assistant(LONG, ts="2026-01-01T00:00:00Z"),
                _user("ok next", ts="2026-01-01T00:02:00Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert sig.skip_eligible == 1
        assert sig.fast_skips == 0

    def test_empty_assistant_message_does_not_desync_fast_skip(self, tmp_path):
        # An empty assistant turn (pure tool_use, no output) creates no response
        # at parse time, so _ordered_events must not consume a response slot for
        # it. Otherwise a later real answer's slot is consumed early, the slow
        # reply below is paired with a future-timestamped response, the gap goes
        # negative, and a spurious fast_skip is recorded.
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("explain", ts="2026-01-01T00:00:00Z"),
                _empty_assistant(ts="2026-01-01T00:00:00Z"),
                _assistant(LONG, ts="2026-01-01T00:00:01Z"),  # real answer #1
                # +199s: a slow, considered reply — NOT a fast skip.
                _user("here is my careful follow-up", ts="2026-01-01T00:03:20Z"),
                _assistant(LONG, ts="2026-01-01T00:03:21Z"),  # real answer #2
                _user("thanks", ts="2026-01-01T00:07:00Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert sig.fast_skips == 0

    def test_short_answer_not_skip_eligible(self, tmp_path):
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("hi", ts="2026-01-01T00:00:00Z"),
                _assistant("short reply", ts="2026-01-01T00:00:00Z"),
                _user("ok", ts="2026-01-01T00:00:01Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert sig.skip_eligible == 0

    def test_baseline_captures_output_tokens_by_stratum(self, tmp_path):
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("task", ts="2026-01-01T00:00:00Z"),
                _assistant("a reply", ts="2026-01-01T00:00:01Z", out_tokens=420, in_tokens=5000),
            ],
        )
        _, baseline = extract_signals([p])
        assert baseline.total_samples == 1
        # new_user_ask, input bucket "s" (5000), opus, no tools in this session
        mean, _, n = baseline.lookup("opus|new_user_ask|s|notools")
        assert n == 1
        assert mean == 420.0

    def test_reply_split_over_lines_is_one_response(self, tmp_path):
        # thinking + text + two tool calls share one message id and one usage.
        # The second tool call lands after the first tool's result, as it does
        # when Claude Code runs calls while the reply is still streaming.
        thinking, text, call_1, call_2 = _reply_lines(
            "msg_1",
            [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "I will read both files"},
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {}},
                {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
            ],
            ts=[f"2026-01-01T00:00:0{i}Z" for i in (1, 2, 3, 5)],
            out_tokens=900,
        )
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("task", ts="2026-01-01T00:00:00Z"),
                thinking,
                text,
                call_1,
                _tool_result(ts="2026-01-01T00:00:04Z"),
                call_2,
                _tool_result(ts="2026-01-01T00:00:06Z"),
                _assistant("done", ts="2026-01-01T00:00:07Z", out_tokens=100),
            ],
        )
        responses, _, _ = _parse_session(p)
        assert [(r.words, r.output_tokens) for r in responses] == [(5, 900), (1, 100)]

        sig, baseline = extract_signals([p])
        assert sig.asst_responses == 2
        assert {k: (a.n, a.mean) for k, a in baseline.strata.items()} == {
            "opus|new_user_ask|s|tools": (1, 900.0),
            "opus|mechanical_continuation|s|tools": (1, 100.0),
        }

    def test_split_reply_keeps_fast_skip_pairing(self, tmp_path):
        # The answer's text is followed by a tool call in the same reply, and the
        # gap is measured from the reply's last line. The second, slow reply
        # shows that the two passes over the file stay in step.
        blocks = [
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": LONG},
            {"type": "tool_use", "id": "t1", "name": "ExitPlanMode", "input": {}},
        ]
        first = _reply_lines(
            "msg_1", blocks, ts=[f"2026-01-01T00:00:0{i}Z" for i in (1, 2, 3)], out_tokens=600
        )
        second = _reply_lines(
            "msg_2", blocks, ts=[f"2026-01-01T00:01:0{i}Z" for i in (1, 2, 3)], out_tokens=600
        )
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("plan it", ts="2026-01-01T00:00:00Z"),
                *first,
                _user("go on", ts="2026-01-01T00:00:05Z"),
                *second,
                _user("a considered reply", ts="2026-01-01T00:05:00Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert (sig.asst_responses, sig.long_outputs) == (2, 2)
        assert (sig.skip_eligible, sig.fast_skips) == (2, 1)

    def test_reply_continuing_after_a_human_message_keeps_its_time(self, tmp_path):
        # The user reacts slowly to the text while the same reply goes on to
        # call a tool. The later line must not move the reply past the reaction.
        text, call = _reply_lines(
            "msg_1",
            [
                {"type": "text", "text": LONG},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
            ],
            ts=["2026-01-01T00:00:01Z", "2026-01-01T00:05:10Z"],
            out_tokens=600,
        )
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("explain", ts="2026-01-01T00:00:00Z"),
                text,
                _user("a considered reply", ts="2026-01-01T00:05:00Z"),
                call,
            ],
        )
        sig, _ = extract_signals([p])
        assert (sig.asst_responses, sig.skip_eligible, sig.fast_skips) == (1, 1, 0)

    def test_text_after_the_reaction_is_not_a_fast_skip(self, tmp_path):
        short, rest = _reply_lines(
            "msg_1",
            [{"type": "text", "text": "OK"}, {"type": "text", "text": LONG}],
            ts=["2026-01-01T00:00:01Z", "2026-01-01T00:00:03Z"],
            out_tokens=600,
        )
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("explain", ts="2026-01-01T00:00:00Z"),
                short,
                _user("wait", ts="2026-01-01T00:00:02Z"),
                rest,
            ],
        )
        sig, _ = extract_signals([p])
        assert (sig.asst_responses, sig.asst_words, sig.long_outputs) == (1, 401, 1)
        assert (sig.skip_eligible, sig.fast_skips) == (0, 0)

    def test_text_after_a_reaction_to_bare_thinking_is_not_skip_eligible(self, tmp_path):
        thinking, text = _reply_lines(
            "msg_1",
            [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "word " * 400}],
            ts=["2026-01-01T00:00:01Z", "2026-01-01T00:00:03Z"],
            out_tokens=600,
        )
        thinking["message"]["usage"] = {}
        p = _write_session(
            tmp_path,
            "s",
            [
                thinking,
                _user("wait", ts="2026-01-01T00:00:02Z"),
                text,
                _user("next", ts="2026-01-01T00:00:04Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert (sig.asst_responses, sig.asst_words, sig.long_outputs) == (1, 400, 1)
        assert (sig.skip_eligible, sig.fast_skips) == (0, 0)

    def test_echo_of_a_split_reply_is_measured_on_the_whole_reply(self, tmp_path):
        # Neither half reaches the eight words echo_ratio needs on its own.
        asked = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        first, second = _reply_lines(
            "msg_1",
            [
                {"type": "text", "text": "alpha beta gamma delta epsilon"},
                {"type": "text", "text": "zeta eta theta iota kappa"},
            ],
            ts=["2026-01-01T00:00:01Z", "2026-01-01T00:00:02Z"],
            out_tokens=20,
        )
        p = _write_session(tmp_path, "s", [_user(asked, ts="2026-01-01T00:00:00Z"), first, second])
        sig, _ = extract_signals([p])
        assert (sig.asst_words, sig.mean_echo_ratio) == (10, 1.0)

    def test_last_line_without_usage_still_ends_the_reply(self, tmp_path):
        text, call = _reply_lines(
            "msg_1",
            [
                {"type": "text", "text": LONG},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
            ],
            ts=["2026-01-01T00:00:01Z", "2026-01-01T00:00:30Z"],
            out_tokens=600,
        )
        call["message"]["usage"] = {}
        p = _write_session(tmp_path, "s", [text, call, _user("next", ts="2026-01-01T00:00:50Z")])
        sig, _ = extract_signals([p])
        assert sig.fast_skips == 1

    def test_turn_kind_comes_from_the_first_line_even_without_usage(self, tmp_path):
        call, text = _reply_lines(
            "msg_1",
            [
                {"type": "tool_use", "id": "t1", "name": "Read", "input": {}},
                {"type": "text", "text": "done"},
            ],
            ts=["2026-01-01T00:00:01Z", "2026-01-01T00:00:03Z"],
            out_tokens=300,
        )
        call["message"]["usage"] = {}
        result = _tool_result(ts="2026-01-01T00:00:02Z")
        p = _write_session(
            tmp_path, "s", [_user("explain", ts="2026-01-01T00:00:00Z"), call, result, text]
        )
        responses, _, _ = _parse_session(p)
        assert [r.turn_kind for r in responses] == ["new_user_ask"]

    def test_tool_result_makes_session_have_tools(self, tmp_path):
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("task", ts="2026-01-01T00:00:00Z"),
                _assistant("reading", ts="2026-01-01T00:00:01Z", out_tokens=50),
                _tool_result(ts="2026-01-01T00:00:02Z"),
                _assistant("done", ts="2026-01-01T00:00:03Z", out_tokens=200),
            ],
        )
        _, baseline = extract_signals([p])
        # Every response in a tool-using session is stratified as has_tools.
        assert any("|tools" in k for k in baseline.strata)
        assert not any("|notools" in k for k in baseline.strata)

    def test_tool_result_reply_not_counted_as_human(self, tmp_path):
        p = _write_session(
            tmp_path,
            "s",
            [
                _user("task", ts="2026-01-01T00:00:00Z"),
                _assistant("reading", ts="2026-01-01T00:00:01Z"),
                _tool_result(ts="2026-01-01T00:00:02Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert sig.human_msgs == 1  # only the real ask, not the tool_result


class TestRecommendLevel:
    def _sig(self, *, human, interrupts, skip_eligible, fast_skips) -> VerbositySignals:
        s = VerbositySignals()
        s.human_msgs = human
        s.interrupts = interrupts
        s.skip_eligible = skip_eligible
        s.fast_skips = fast_skips
        return s

    def test_too_few_turns_defaults_l2_low(self):
        level, conf, _ = recommend_level(
            self._sig(human=3, interrupts=0, skip_eligible=0, fast_skips=0)
        )
        assert level == 2
        assert conf == "low"

    def test_low_pressure_user_gets_l1(self):
        # 100 turns, almost no interrupts/skips.
        s = self._sig(human=100, interrupts=1, skip_eligible=100, fast_skips=2)
        level, conf, _ = recommend_level(s)
        assert level == 1
        assert conf == "high"

    def test_moderate_pressure_gets_l2(self):
        s = self._sig(human=80, interrupts=8, skip_eligible=80, fast_skips=12)
        level, _, _ = recommend_level(s)
        assert level == 2

    def test_high_pressure_gets_l3(self):
        # Mirrors the real measured user: ~11% interrupt, ~26% skip.
        s = self._sig(human=200, interrupts=29, skip_eligible=119, fast_skips=31)
        level, conf, _ = recommend_level(s)
        assert level == 3
        assert conf == "high"


class TestAnalyze:
    def test_llm_judge_overrides_heuristic(self, tmp_path):
        p = _write_session(
            tmp_path,
            "s",
            [_user("x", ts="2026-01-01T00:00:00Z"), _assistant("y", ts="2026-01-01T00:00:01Z")]
            * 20,
        )

        def judge(signals_dict):
            return 4, "LLM says this user wants caveman mode"

        profile, _ = analyze([p], "/proj", llm_judge=judge)
        assert profile.level == 4
        assert profile.source == "llm"
        assert "caveman" in profile.rationale

    def test_llm_judge_failure_falls_back_to_heuristic(self, tmp_path):
        p = _write_session(
            tmp_path,
            "s",
            [_user("x", ts="2026-01-01T00:00:00Z"), _assistant("y", ts="2026-01-01T00:00:01Z")]
            * 20,
        )

        def bad_judge(signals_dict):
            raise RuntimeError("no api key")

        profile, _ = analyze([p], "/proj", llm_judge=bad_judge)
        assert profile.source == "heuristic"

    def test_profile_roundtrip(self, tmp_path):
        from headroom.learn.verbosity import VerbosityProfile

        prof = VerbosityProfile(
            project_path="/proj",
            level=3,
            confidence="high",
            source="heuristic",
            rationale="because",
            signals={"interrupt_rate": 0.11},
        )
        path = tmp_path / "verbosity.json"
        prof.save(path)
        loaded = VerbosityProfile.load(path)
        assert loaded is not None
        assert loaded.level == 3
        assert loaded.confidence == "high"

    def test_load_missing_returns_none(self, tmp_path):
        from headroom.learn.verbosity import VerbosityProfile

        assert VerbosityProfile.load(tmp_path / "nope.json") is None


class TestWindowsEncoding:
    """Windows defaults text I/O without an explicit encoding to a locale
    codec (e.g. GBK, cp1252) rather than UTF-8. Transcripts containing
    non-ASCII text then raised UnicodeDecodeError, which was silently
    swallowed and produced "Sessions: 0, human turns: 0" (issue #1624).

    ``locale.getpreferredencoding`` is monkeypatched to simulate that
    non-UTF-8 default on any platform, including the UTF-8-default CI/dev
    machines this suite normally runs on.
    """

    def _write_utf8_session(self, tmp_path: Path, name: str, lines: list[dict]) -> Path:
        p = tmp_path / f"{name}.jsonl"
        p.write_text(
            "\n".join(json.dumps(line, ensure_ascii=False) for line in lines),
            encoding="utf-8",
        )
        return p

    def test_parse_session_reads_non_ascii_under_non_utf8_locale(self, tmp_path, monkeypatch):
        monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "cp1252")
        p = self._write_utf8_session(
            tmp_path,
            "s",
            [
                _user("你好，请帮我写代码", ts="2026-01-01T00:00:00Z"),
                _assistant("好的，" + LONG, ts="2026-01-01T00:00:01Z"),
            ],
        )
        responses, humans, _ = _parse_session(p)
        assert len(responses) == 1
        assert len(humans) == 1

    def test_extract_signals_not_empty_under_non_utf8_locale(self, tmp_path, monkeypatch):
        monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "cp1252")
        p = self._write_utf8_session(
            tmp_path,
            "s",
            [
                _user("開始してください", ts="2026-01-01T00:00:00Z"),
                _assistant(LONG, ts="2026-01-01T00:00:01Z"),
            ],
        )
        sig, _ = extract_signals([p])
        assert sig.sessions == 1
        assert sig.asst_responses == 1

    def test_profile_save_load_roundtrip_non_ascii_under_non_utf8_locale(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "cp1252")
        prof = VerbosityProfile(
            project_path="D:\\work\\DPJ",
            level=2,
            confidence="high",
            source="heuristic",
            rationale="用户回复很快，倾向于更简短的回答",
            signals={},
        )
        path = tmp_path / "verbosity.json"
        prof.save(path)
        loaded = VerbosityProfile.load(path)
        assert loaded is not None
        assert loaded.rationale == prof.rationale
        assert loaded.project_path == prof.project_path
