"""Tests for `headroom perf --format {text,json,csv}` (issue #595)."""

from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime, timedelta

import pytest
from click.testing import CliRunner

from headroom.cli.main import main
from headroom.perf import analyzer
from headroom.perf.analyzer import (
    PerfRecord,
    PerfReport,
    TransformRecord,
    build_overhead_summary,
    build_perf_summary,
    build_savings_audit,
    perf_records_as_dicts,
)


@pytest.fixture(autouse=True)
def _default_workspace(monkeypatch, tmp_path_factory):
    """These tests read the default ``~/.headroom`` layout, which the
    suite-wide workspace override would hide. Unsetting it makes ``~`` the
    workspace, so give each test a scratch home: the text report loads the
    compression history, and that loader can rewrite ``~/.headroom/toin.json``."""
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _sample_report() -> PerfReport:
    """A small report with two models, cache numbers, and a transform."""
    return PerfReport(
        perf_records=[
            PerfRecord(
                timestamp="2026-06-05 10:00:00,000",
                request_id="hr_1",
                model="claude-sonnet-4.5",
                num_messages=10,
                tokens_before=1000,
                tokens_after=400,
                tokens_saved=600,
                cache_read=800,
                cache_write=200,
                cache_hit_pct=80,
                optimization_ms=12.0,
                transforms=["content_router"],
            ),
            PerfRecord(
                timestamp="2026-06-05 11:00:00,000",
                request_id="hr_2",
                model="claude-opus-4-8",
                num_messages=4,
                tokens_before=1000,
                tokens_after=600,
                tokens_saved=400,
                cache_read=200,
                cache_write=0,
                cache_hit_pct=100,
                optimization_ms=8.0,
                transforms=["content_router"],
            ),
        ],
        transform_records=[
            TransformRecord(
                timestamp="2026-06-05 10:00:00,000",
                name="content_router",
                tokens_before=2000,
                tokens_after=1000,
                tokens_saved=1000,
            ),
        ],
        log_files_read=1,
        total_lines_parsed=42,
        requested_hours=24.0,
        oldest_kept_ts="2026-06-05 10:00:00,000",
        newest_kept_ts="2026-06-05 11:00:00,000",
    )


# ---------------------------------------------------------------------------
# Pure builders
# ---------------------------------------------------------------------------


def test_build_perf_summary_totals_and_pct():
    summary = build_perf_summary(_sample_report())

    assert summary["total_requests"] == 2
    assert summary["total_tokens_before"] == 2000
    assert summary["total_tokens_after"] == 1000
    assert summary["tokens_saved"] == 1000
    # 1000 / 2000 == 50.0%
    assert summary["savings_pct"] == 50.0
    # cache: read 1000, write 200 -> 1000 / 1200 == 83.3%
    assert summary["cache_read_tokens"] == 1000
    assert summary["cache_write_tokens"] == 200
    assert summary["cache_hit_pct"] == 83.3
    assert summary["window_hours"] == 24.0
    assert summary["savings_audit"]["prompt_reduction_tokens"] == 1000
    assert summary["savings_audit"]["accounting_delta_tokens"] == 0


def test_build_perf_summary_by_model_and_transform():
    summary = build_perf_summary(_sample_report())

    models = {m["model"]: m for m in summary["by_model"]}
    assert set(models) == {"claude-sonnet-4.5", "claude-opus-4-8"}
    assert models["claude-sonnet-4.5"]["tokens_saved"] == 600
    assert models["claude-sonnet-4.5"]["savings_pct"] == 60.0
    assert models["claude-opus-4-8"]["savings_pct"] == 40.0

    assert summary["by_transform"][0]["transform"] == "content_router"
    assert summary["by_transform"][0]["tokens_saved"] == 1000
    assert summary["by_transform"][0]["uses"] == 1


def test_build_perf_summary_empty_report_no_zero_division():
    summary = build_perf_summary(PerfReport(requested_hours=168.0))
    assert summary["total_requests"] == 0
    assert summary["savings_pct"] == 0.0
    assert summary["cache_hit_pct"] == 0.0
    assert summary["by_model"] == []
    assert summary["overhead"]["optimization_ms"]["count"] == 0


def test_build_overhead_summary_attributes_slow_stages():
    report = PerfReport(
        perf_records=[
            PerfRecord(
                timestamp="2026-06-05 10:00:00,000",
                request_id="fast",
                model="gpt-5",
                tokens_before=1000,
                tokens_after=500,
                tokens_saved=500,
                optimization_ms=100.0,
                total_ms=300.0,
                stages={"cache_align": 10.0, "content_router": 90.0},
            ),
            PerfRecord(
                timestamp="2026-06-05 10:01:00,000",
                request_id="slow",
                model="gpt-5",
                tokens_before=1000,
                tokens_after=500,
                tokens_saved=500,
                optimization_ms=700.0,
                total_ms=900.0,
                stages={"kompress": 650.0, "content_router": 40.0},
            ),
        ]
    )

    overhead = build_overhead_summary(report, slow_threshold_ms=500.0)

    assert overhead["optimization_ms"]["count"] == 2
    assert overhead["optimization_ms"]["average_ms"] == 400.0
    assert overhead["optimization_ms"]["p50_ms"] == 400.0
    assert overhead["optimization_ms"]["p95_ms"] == 670.0
    assert overhead["optimization_ms"]["p99_ms"] == 694.0
    assert overhead["optimization_ms"]["slow_request_count"] == 1
    assert overhead["stage_breakdown"][0]["stage"] == "kompress"
    assert overhead["stage_breakdown"][0]["total_ms"] == 650.0
    assert overhead["top_slow_requests"][0]["request_id"] == "slow"
    assert overhead["top_slow_requests"][0]["slowest_stage"] == "kompress"


def test_build_savings_audit_surfaces_accounting_deltas():
    report = PerfReport(
        perf_records=[
            PerfRecord(
                timestamp="2026-06-05 10:00:00,000",
                request_id="hr_bad",
                model="gpt-5",
                tokens_before=100,
                tokens_after=90,
                tokens_saved=250,
            ),
            PerfRecord(
                timestamp="2026-06-05 10:01:00,000",
                request_id="hr_growth",
                model="gpt-5",
                tokens_before=100,
                tokens_after=120,
                tokens_saved=1,
            ),
        ]
    )

    audit = build_savings_audit(report)

    assert audit["logged_tokens_saved"] == 251
    assert audit["prompt_reduction_tokens"] == 10
    assert audit["accounting_delta_tokens"] == 241
    assert audit["record_counts"]["with_accounting_delta"] == 2
    assert audit["record_counts"]["logged_saved_gt_tokens_before"] == 1
    assert audit["record_counts"]["prompt_grew_but_logged_savings_positive"] == 1
    assert audit["suspicious_records"][0]["request_id"] == "hr_bad"
    assert "logged_saved_gt_tokens_before" in audit["suspicious_records"][0]["reasons"]


def test_perf_records_as_dicts_roundtrips_fields():
    dicts = perf_records_as_dicts(_sample_report())
    assert len(dicts) == 2
    assert dicts[0]["request_id"] == "hr_1"
    assert dicts[0]["tokens_saved"] == 600
    # transforms stays a list for JSON consumers
    assert dicts[0]["transforms"] == ["content_router"]


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------


def _patch_report(monkeypatch, report: PerfReport) -> None:
    monkeypatch.setattr(analyzer, "parse_log_files", lambda last_n_hours=168.0: report)


def test_perf_json_format(runner, monkeypatch):
    _patch_report(monkeypatch, _sample_report())
    result = runner.invoke(main, ["perf", "--format", "json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["savings_pct"] == 50.0
    assert "by_model" in data
    assert data["total_requests"] == 2
    assert data["overhead"]["optimization_ms"]["p95_ms"] == 11.8


def test_perf_json_survives_litellm_provider_banner(tmp_path):
    """Pricing an unknown model makes litellm print() its "Provider List"
    banner to stdout unless suppressed. The perf CLI imports no module that
    suppresses it, so the pricing module has to.

    Runs in a fresh interpreter: the flag is set at import time, and
    reloading the module in-process would leave stale class references
    behind for later tests.
    """
    import subprocess
    import sys

    pytest.importorskip("litellm")
    script = (
        "import json, litellm\n"
        "assert not litellm.suppress_debug_info\n"
        "from headroom.perf.analyzer import build_perf_summary, PerfReport, PerfRecord\n"
        "rec = PerfRecord(timestamp='2026-06-05 10:00:00,000', request_id='hr_1',\n"
        "    model='no-such-model-banner-probe', num_messages=1, tokens_before=10,\n"
        "    tokens_after=5, tokens_saved=5, cache_read=0, cache_write=0,\n"
        "    cache_hit_pct=0, optimization_ms=1.0, transforms=[])\n"
        "print(json.dumps(build_perf_summary(PerfReport(perf_records=[rec]))))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "LITELLM_SUPPRESS_DEBUG_INFO"}
    env["HOME"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "Provider List" not in result.stdout
    assert json.loads(result.stdout)["total_requests"] == 1


def test_perf_json_raw_is_array(runner, monkeypatch):
    _patch_report(monkeypatch, _sample_report())
    result = runner.invoke(main, ["perf", "--format", "json", "--raw"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) == 2
    assert data[0]["request_id"] == "hr_1"


def test_perf_json_raw_preserves_client_field(runner, monkeypatch):
    report = _sample_report()
    report.perf_records[0].client = "codex"
    _patch_report(monkeypatch, report)

    result = runner.invoke(main, ["perf", "--format", "json", "--raw"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data[0]["client"] == "codex"


def test_parse_perf_line_preserves_client_field(monkeypatch, tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "proxy.log").write_text(
        "2026-06-10 10:00:00,000 - headroom.proxy - INFO - "
        "[hr_codex] PERF model=gpt-5 msgs=3 tok_before=1000 "
        "tok_after=90 tok_saved=910 cache_read=0 cache_write=0 "
        "cache_hit_pct=0 opt_ms=12 transforms=content_router client=codex\n"
    )
    monkeypatch.setattr(analyzer, "LOG_DIR", log_dir)

    report = analyzer.parse_log_files(last_n_hours=0)

    assert len(report.perf_records) == 1
    assert report.perf_records[0].client == "codex"


def _perf_line(ts: datetime, client: str) -> str:
    return (
        f"{ts.strftime('%Y-%m-%d %H:%M:%S')},000 - headroom.proxy - INFO - "
        f"[hr_x] PERF model=gpt-5 msgs=3 tok_before=1000 "
        f"tok_after=90 tok_saved=910 cache_read=0 cache_write=0 "
        f"cache_hit_pct=0 opt_ms=12 transforms=content_router client={client}\n"
    )


def _write_log(path, text: str, mtime: datetime) -> None:
    path.write_text(text)
    stamp = mtime.timestamp()
    os.utime(path, (stamp, stamp))


def test_windowed_parse_skips_rotated_logs_older_than_the_cutoff(monkeypatch, tmp_path):
    """A windowed query must cost O(window), not O(total log history).

    `/stats` recomputes throughput over the last hour on a 10s cache TTL, so
    reading every rotated log each time made the endpoint slower the longer
    the proxy had been running.
    """
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    now = datetime.now()
    _write_log(
        log_dir / "proxy.log.1",
        _perf_line(now - timedelta(days=3), "stale"),
        now - timedelta(days=3),
    )
    _write_log(log_dir / "proxy.log", _perf_line(now - timedelta(minutes=5), "live"), now)
    monkeypatch.setattr(analyzer, "LOG_DIR", log_dir)

    report = analyzer.parse_log_files(last_n_hours=1.0)

    assert [r.client for r in report.perf_records] == ["live"]
    # The stale file was never opened, so its lines were never even counted.
    # Asserted before the counters below because a read-then-filter
    # implementation also yields the right records -- only the work differs.
    assert report.total_lines_parsed == 1
    assert report.log_files_read == 1
    assert report.log_files_skipped == 1


def test_unwindowed_parse_still_reads_every_rotated_log(monkeypatch, tmp_path):
    """`--hours 0` means "all data" and must not prune anything."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    now = datetime.now()
    _write_log(
        log_dir / "proxy.log.1",
        _perf_line(now - timedelta(days=3), "stale"),
        now - timedelta(days=3),
    )
    _write_log(log_dir / "proxy.log", _perf_line(now - timedelta(minutes=5), "live"), now)
    monkeypatch.setattr(analyzer, "LOG_DIR", log_dir)

    report = analyzer.parse_log_files(last_n_hours=0)

    assert {r.client for r in report.perf_records} == {"stale", "live"}
    assert report.log_files_skipped == 0
    assert report.log_files_read == 2


def test_perf_csv_by_model(runner, monkeypatch):
    _patch_report(monkeypatch, _sample_report())
    result = runner.invoke(main, ["perf", "--format", "csv"])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(io.StringIO(result.output)))
    assert {r["model"] for r in rows} == {"claude-sonnet-4.5", "claude-opus-4-8"}
    sonnet = next(r for r in rows if r["model"] == "claude-sonnet-4.5")
    assert sonnet["tokens_saved"] == "600"
    assert sonnet["prompt_reduction_tokens"] == "600"
    assert sonnet["accounting_delta_tokens"] == "0"


def test_perf_csv_raw_per_record(runner, monkeypatch):
    report = _sample_report()
    report.perf_records[0].client = "codex"
    _patch_report(monkeypatch, report)
    result = runner.invoke(main, ["perf", "--format", "csv", "--raw"])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(io.StringIO(result.output)))
    assert len(rows) == 2
    assert rows[0]["request_id"] == "hr_1"
    assert rows[0]["client"] == "codex"
    # transforms flattened to a string cell
    assert rows[0]["transforms"] == "content_router"


def test_perf_text_default_unchanged(runner, monkeypatch):
    _patch_report(monkeypatch, _sample_report())
    result = runner.invoke(main, ["perf"])
    assert result.exit_code == 0, result.output
    assert "Headroom Performance Report" in result.output
    assert "p50/p95/p99" in result.output


def test_perf_rejects_unknown_format(runner, monkeypatch):
    _patch_report(monkeypatch, _sample_report())
    result = runner.invoke(main, ["perf", "--format", "xml"])
    assert result.exit_code != 0


def test_parse_perf_line_preserves_blank_client_field(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr(analyzer, "LOG_DIR", logs_dir)
    (logs_dir / "proxy.log").write_text(
        "2026-06-10 10:00:00,000 - headroom.proxy - INFO - [req-blank] PERF "
        "model=gpt-5 msgs=1 tok_before=100 tok_after=50 tok_saved=50 "
        "cache_read=0 cache_write=0 cache_hit_pct=0 opt_ms=1 transforms=test client=\n",
        encoding="utf-8",
    )

    report = analyzer.parse_log_files(last_n_hours=0)

    assert len(report.perf_records) == 1
    assert report.perf_records[0].client == ""


def test_throughput_parsing_and_calculations(monkeypatch, tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setattr(analyzer, "LOG_DIR", logs_dir)

    log_content = (
        '2026-06-10 10:00:00,000 - headroom.proxy - INFO - [req1] STAGE_TIMINGS {"event": "stage_timings", "stages": {"compression_first_stage": 100.0, "upstream_connect": 50.0}}\n'
        "2026-06-10 10:00:01,000 - headroom.proxy - INFO - [req1] PERF model=gpt-5 msgs=1 tok_before=1000 tok_after=400 tok_saved=600 opt_ms=10 total_ms=500 tok_out=500 ttfb_ms=100 transforms=test client=codex\n"
        '2026-06-10 10:00:02,000 - headroom.proxy - INFO - [req2] STAGE_TIMINGS {"event": "stage_timings", "stages": {"compression": 200.0, "upstream_connect": 50.0}}\n'
        "2026-06-10 10:00:03,000 - headroom.proxy - INFO - [req2] PERF model=gpt-5 msgs=1 tok_before=2000 tok_after=1000 tok_saved=1000 opt_ms=20 total_ms=1000 tok_out=1000 ttfb_ms=200 transforms=test client=codex\n"
        "2026-06-10 10:00:05,000 - headroom.proxy - INFO - [req3] PERF model=gpt-5 msgs=1 tok_before=1500 tok_after=500 tok_saved=1000 opt_ms=15 total_ms=600 tok_out=600 ttfb_ms=150 transforms=test client=codex\n"
        '2026-06-10 10:00:06,000 - headroom.proxy - INFO - [req4] STAGE_TIMINGS {"event": "stage_timings", "stages": {"compression_first_stage": 150.0, "upstream_connect": 50.0}}\n'
        "2026-06-10 10:00:07,000 - headroom.proxy - INFO - [req4] PERF model=gpt-5 msgs=1 tok_before=1200 tok_after=300 tok_saved=900 opt_ms=12 total_ms=400 tok_out=400 ttfb_ms=80 transforms=test client=codex\n"
        '2026-06-10 10:00:08,000 - headroom.proxy - INFO - [req5] STAGE_TIMINGS {"event": "stage_timings", "stages": {"compression_first_stage": 50.0, "upstream_connect": 50.0}}\n'
        "2026-06-10 10:00:09,000 - headroom.proxy - INFO - [req5] PERF model=gpt-5 msgs=1 tok_before=800 tok_after=200 tok_saved=600 opt_ms=5 total_ms=300 tok_out=300 ttfb_ms=50 transforms=test client=codex\n"
    )
    (logs_dir / "proxy.log").write_text(log_content, encoding="utf-8")

    report = analyzer.parse_log_files(last_n_hours=0)

    assert len(report.perf_records) == 5

    assert report.perf_records[0].request_id == "req1"
    assert report.perf_records[0].total_ms == 500.0
    assert report.perf_records[0].tokens_out == 500
    assert report.perf_records[0].ttfb_ms == 100.0
    assert report.perf_records[0].stages == {
        "compression_first_stage": 100.0,
        "upstream_connect": 50.0,
    }

    assert report.perf_records[2].request_id == "req3"
    assert report.perf_records[2].stages == {}

    summary = build_perf_summary(report)
    assert "throughput" in summary
    tp = summary["throughput"]

    rolling = tp["rolling"]
    assert rolling["input_wall_clock"] > 0
    assert rolling["input_active_p50"] == 2500.0
    assert rolling["compression_p50"] == 10000.0


def test_throughput_empty_and_percentiles():
    from headroom.perf.analyzer import (
        PerfReport,
        _calculate_throughput_stats,
        _percentile,
        calculate_throughput,
    )

    # Empty percentiles
    assert _percentile([], 0.5) == 0.0

    # Percentiles boundary checks
    assert _percentile([10.0], 0.5) == 10.0
    assert _percentile([10.0, 20.0], 0.5) == 15.0
    assert _percentile([10.0, 20.0], 0.0) == 10.0
    assert _percentile([10.0, 20.0], 1.0) == 20.0
    assert _percentile([10.0, 20.0], 1.5) == 20.0

    # Empty calculate_throughput
    empty_report = PerfReport()
    tp = calculate_throughput(empty_report)
    assert tp["rolling"]["input_wall_clock"] == 0.0
    assert tp["current"]["input_wall_clock"] == 0.0

    # _calculate_throughput_stats with empty records
    stats = _calculate_throughput_stats([], 10.0)
    assert stats["input_wall_clock"] == 0.0


# ---- savings attributed to named sources -----------------------------------
# The PERF line carried `savings=` and the parser decoded it from the start, but
# nothing rendered it, so a paid extension's contribution was invisible in the
# report operators actually read.


def _savings_perf_line(encoded: str, req: int = 1) -> str:
    return (
        f"2026-08-31 16:00:0{req},000 - headroom.proxy - INFO - [hr_1_00000{req}] PERF "
        "model=claude-haiku-4-5 msgs=12 tok_before=59343 tok_after=30613 "
        "tok_saved=28730 tok_inflated=0 tool_saved=0 total_saved=28730 cache_read=0 "
        "cache_write=0 cache_hit_pct=0 opt_ms=12 total_ms=900 tok_out=100 "
        f"ttfb_ms=800 savings={encoded} transforms=turn_hook"
    )


def _report_for(lines: list[str], tmp_path, monkeypatch) -> str:
    """Render a report over `lines`, using this file's established LOG_DIR seam.

    Deliberately NOT `HEADROOM_WORKSPACE_DIR`: that env var flips which branch
    resolves the log directory, which changes behaviour for the rotated-log
    tests above.
    """
    from headroom.perf import analyzer

    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "proxy.log").write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(analyzer, "LOG_DIR", logs)
    return analyzer.format_report(analyzer.parse_log_files(last_n_hours=0))


def test_dollar_only_source_is_reported_with_zero_tokens(tmp_path, monkeypatch):
    """A router saves DOLLARS and exactly zero tokens; both must be legible.

    routemegood sends the same tokens to a cheaper model, so every token-savings
    channel records nothing for it. Rendering the $ beside a 0-token row is the
    only honest option — folding them together would invent a saving.
    """
    from headroom.proxy.savings_attribution import encode

    out = _report_for(
        [
            _savings_perf_line(
                encode([{"source": "routemegood", "tokens": 0, "usd": 0.1257, "realized": True}])
            )
        ],
        tmp_path,
        monkeypatch,
    )
    assert "Savings by Source" in out
    assert "routemegood" in out
    assert "0 tokens" in out
    assert "$0.13" in out


def test_token_source_and_dollar_source_coexist(tmp_path, monkeypatch):
    from headroom.proxy.savings_attribution import encode

    out = _report_for(
        [
            _savings_perf_line(
                encode(
                    [
                        {"source": "routemegood", "tokens": 0, "usd": 0.0431, "realized": True},
                        {"source": "lossless_guard", "tokens": 2233, "usd": 0.0, "realized": True},
                    ]
                )
            )
        ],
        tmp_path,
        monkeypatch,
    )
    assert "routemegood" in out and "lossless_guard" in out
    assert "2,233 tokens" in out


def test_no_section_when_nothing_attributed(tmp_path, monkeypatch):
    out = _report_for([_savings_perf_line("none")], tmp_path, monkeypatch)
    assert "Savings by Source" not in out


def test_coalesced_savings_rows_count_every_event_in_text_and_summary():
    """A PERF row summed from 3 recordings is 3 events; a row without the field is 1."""
    report = PerfReport(
        perf_records=[
            PerfRecord(
                timestamp="2026-06-05 10:00:00,000",
                request_id="hr_1",
                savings_breakdown=[
                    {"source": "tool_search", "tokens": 300, "events": 3},
                    {"source": "router", "tokens": 5},
                ],
            )
        ]
    )

    by_source = {row["source"]: row["events"] for row in build_perf_summary(report)["by_source"]}
    assert by_source == {"tool_search": 3, "router": 1}
    assert "tool_search: 3 events" in analyzer.format_report(report)


def _report_with_transform_coverage(perf_saved: int, transform_saved: int) -> PerfReport:
    return PerfReport(
        perf_records=[
            PerfRecord(
                timestamp="2026-06-05 10:00:00,000",
                request_id="hr_1",
                tokens_before=perf_saved + 1000,
                tokens_after=1000,
                tokens_saved=perf_saved,
                transforms=["content_router"],
            )
        ],
        transform_records=[
            TransformRecord(
                timestamp="2026-06-05 10:00:00,000",
                name="content_router",
                tokens_before=perf_saved + 1000,
                tokens_after=perf_saved + 1000 - transform_saved,
                tokens_saved=transform_saved,
            )
        ],
    )


def test_transform_table_hidden_when_stage_lines_cover_small_share():
    """#5348: 238K stage-level saved against 10.5M PERF total is a sliver."""
    out = analyzer.format_report(_report_with_transform_coverage(10_505_768, 237_868))
    assert "Transform Effectiveness" not in out
    assert "content_router:" not in out


def test_transform_table_shown_when_stage_lines_cover_total():
    out = analyzer.format_report(_report_with_transform_coverage(1000, 1000))
    assert "Transform Effectiveness" in out
    assert "content_router: 50.0% avg reduction, 1 uses, 1,000 saved" in out


def test_transform_table_shown_when_perf_total_is_zero():
    report = PerfReport(
        perf_records=[
            PerfRecord(
                timestamp="2026-06-05 10:00:00,000",
                request_id="hr_1",
                tokens_before=1000,
                tokens_after=1000,
                tokens_saved=0,
            )
        ],
        transform_records=[
            TransformRecord(
                timestamp="2026-06-05 10:00:00,000",
                name="content_router",
                tokens_before=1000,
                tokens_after=600,
                tokens_saved=400,
            )
        ],
    )
    out = analyzer.format_report(report)
    assert "Transform Effectiveness" in out
    assert "content_router: 40.0% avg reduction, 1 uses, 400 saved" in out
