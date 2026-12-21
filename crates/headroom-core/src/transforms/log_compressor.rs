//! Log/build-output compressor — Rust port of
//! `headroom.transforms.log_compressor`.
//!
//! Compresses build and test output (pytest, npm, cargo, jest, make,
//! generic). Typical input: 10,000+ lines with 5-10 actual errors.
//! Typical compression: 10-50×.
//!
//! # Pipeline
//!
//! 1. Format detection (pytest / npm / cargo / jest / make / generic).
//! 2. Per-line classification: level (ERROR/FAIL/WARN/INFO/DEBUG/TRACE),
//!    stack-trace membership, summary-line membership.
//! 3. Per-line scoring (level base + stack-trace + summary boosts).
//! 4. Adaptive total-lines budget via
//!    [`crate::transforms::adaptive_sizer::compute_optimal_k`].
//! 5. Category selection: errors (first/last/top), fails, warnings
//!    (deduped), stack traces, summaries; context window around each
//!    selection; final adaptive cap.
//! 6. Optional CCR storage when `compression_ratio < 0.5`.
//!
//! # Bug fixes vs Python (2026-04-30)
//!
//! Each fix is paired with a `fixed_in_3e5` parity-fixture marker.
//!
//! - **Stack-trace state machine.** Python's machine terminated on any
//!   blank line, dropping mid-trace lines from chained-exception
//!   traces (which embed blank separators between cause groups). The
//!   Rust dispatcher tracks per-flavor termination rules: Python
//!   `Traceback` ends on a non-indented non-blank line *after at least
//!   one indented frame*; JS at the next non-`at`-prefixed line
//!   immediately after the last `at` frame; etc.
//! - **Conservative dedupe.** Python's `_dedupe_similar` blanket-
//!   normalized digits/paths/hex into single tokens, so segfaults at
//!   different addresses or test failures with different IDs collapsed
//!   into a single survivor. The Rust normalizer preserves the
//!   *message prefix* (everything before the first `:` or `=`) so two
//!   distinct errors with the same trailing address pattern stay
//!   distinct, and only the trailing variable region is tokenized.
//! - **Loud CCR failures.** Python silently swallowed all exceptions
//!   from the store. Rust emits `tracing::warn!` and the Python shim
//!   logs at `warning` level so operators see misconfigured stores.
//! - **`LogLevel::FAIL` is documented as cosmetic-equivalent to
//!   `ERROR`.** Both score 1.0 in Python; the distinction is purely
//!   for human-readable summary output. Preserved for parity but
//!   future code should treat them as equivalent.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use md5::{Digest, Md5};
use regex::Regex;

use crate::ccr::CcrStore;
use crate::transforms::adaptive_sizer::compute_optimal_k;

// ─── Types ──────────────────────────────────────────────────────────────

/// Detected log format. `Generic` is the fall-through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogFormat {
    Pytest,
    Npm,
    Cargo,
    Jest,
    Make,
    Generic,
}

impl LogFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            LogFormat::Pytest => "pytest",
            LogFormat::Npm => "npm",
            LogFormat::Cargo => "cargo",
            LogFormat::Jest => "jest",
            LogFormat::Make => "make",
            LogFormat::Generic => "generic",
        }
    }
}

/// Per-line log level. ERROR/FAIL are scored equivalently — the
/// distinction is cosmetic (preserved for parity with Python's enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogLevel {
    Error,
    Fail,
    Warn,
    Info,
    Debug,
    Trace,
    Unknown,
}

impl LogLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            LogLevel::Error => "error",
            LogLevel::Fail => "fail",
            LogLevel::Warn => "warn",
            LogLevel::Info => "info",
            LogLevel::Debug => "debug",
            LogLevel::Trace => "trace",
            LogLevel::Unknown => "unknown",
        }
    }
}

/// One classified log line.
///
/// `Eq`/`Hash` are based on `line_number` only (matches Python's custom
/// dunders). Two `LogLine`s at the same line_number are considered the
/// same entry regardless of content/level — supports the set-based
/// dedupe in selection.
#[derive(Debug, Clone)]
pub struct LogLine {
    pub line_number: usize,
    pub content: String,
    pub level: LogLevel,
    pub is_stack_trace: bool,
    pub is_summary: bool,
    /// Error only via an uppercase level token right after a `0` that is not
    /// a numbered ID (`with 0 ERROR entries`, but not `worker 0 ERROR`):
    /// likely a zero count, so it is ranked below genuine errors and only
    /// fills error quota that genuine errors left unused.
    pub low_confidence_error: bool,
    pub score: f32,
}

impl PartialEq for LogLine {
    fn eq(&self, other: &Self) -> bool {
        self.line_number == other.line_number
    }
}

impl Eq for LogLine {}

impl std::hash::Hash for LogLine {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.line_number.hash(state);
    }
}

impl LogLine {
    pub fn new(line_number: usize, content: impl Into<String>) -> Self {
        Self {
            line_number,
            content: content.into(),
            level: LogLevel::Unknown,
            is_stack_trace: false,
            is_summary: false,
            low_confidence_error: false,
            score: 0.0,
        }
    }
}

/// Compressor configuration. Defaults match Python `LogCompressorConfig`.
#[derive(Debug, Clone)]
pub struct LogCompressorConfig {
    pub max_errors: usize,
    pub error_context_lines: usize,
    pub keep_first_error: bool,
    pub keep_last_error: bool,
    pub max_stack_traces: usize,
    pub stack_trace_max_lines: usize,
    pub max_warnings: usize,
    pub dedupe_warnings: bool,
    pub keep_summary_lines: bool,
    pub max_total_lines: usize,
    pub enable_ccr: bool,
    pub min_lines_for_ccr: usize,
    /// Compression ratio threshold for CCR storage. Python defaults to
    /// 0.5 inline; promoted to a config field here.
    pub min_compression_ratio_for_ccr: f64,
    /// When a trace exceeds `stack_trace_max_lines`, collapse runtime/stdlib
    /// frames into a `[... N runtime frames collapsed]` marker instead of
    /// blindly truncating the tail (which drops app frames and chain heads).
    pub collapse_runtime_frames: bool,
    /// First N frames always kept when collapsing (top of the trace).
    pub trace_head_frames: usize,
    /// App-code (non-runtime) frames kept beyond the head when collapsing.
    pub trace_app_frames: usize,
}

impl Default for LogCompressorConfig {
    fn default() -> Self {
        Self {
            max_errors: 10,
            error_context_lines: 3,
            keep_first_error: true,
            keep_last_error: true,
            max_stack_traces: 3,
            stack_trace_max_lines: 20,
            max_warnings: 5,
            dedupe_warnings: true,
            keep_summary_lines: true,
            max_total_lines: 100,
            enable_ccr: true,
            min_lines_for_ccr: 50,
            min_compression_ratio_for_ccr: 0.5,
            collapse_runtime_frames: true,
            trace_head_frames: 3,
            trace_app_frames: 5,
        }
    }
}

/// Compression result.
#[derive(Debug, Clone)]
pub struct LogCompressionResult {
    pub compressed: String,
    pub original: String,
    pub original_line_count: usize,
    pub compressed_line_count: usize,
    pub format_detected: LogFormat,
    pub compression_ratio: f64,
    pub cache_key: Option<String>,
    pub stats: BTreeMap<String, u64>,
}

impl LogCompressionResult {
    pub fn tokens_saved_estimate(&self) -> i64 {
        let chars_saved = self.original.len() as i64 - self.compressed.len() as i64;
        chars_saved.max(0) / 4
    }
    pub fn lines_omitted(&self) -> usize {
        self.original_line_count
            .saturating_sub(self.compressed_line_count)
    }
}

/// Sidecar diagnostics not returned by the parity-equal API.
#[derive(Debug, Clone, Default)]
pub struct LogCompressorStats {
    pub format: Option<LogFormat>,
    pub stack_traces_seen: usize,
    pub stack_traces_kept: usize,
    pub warnings_dropped_by_dedupe: usize,
    pub lines_dropped_by_global_cap: usize,
    pub runtime_frames_collapsed: usize,
    pub ccr_emitted: bool,
    pub ccr_skip_reason: Option<&'static str>,
    /// Nothing classified was selected, so unclassified outliers were kept.
    pub unclassified_fallback: bool,
}

// ─── Format detector ────────────────────────────────────────────────────

/// Inline static-table format detector. Walks the first 100 lines and
/// picks the format with the most marker hits (Python parity).
struct FormatDetector {
    matchers: Vec<(LogFormat, AhoCorasick)>,
}

impl FormatDetector {
    fn new() -> Self {
        let table: &[(LogFormat, &[&str])] = &[
            (
                LogFormat::Pytest,
                &[
                    "=== FAILURES",
                    "=== ERRORS",
                    "=== test session",
                    "=== short test summary",
                    "PASSED [",
                    "FAILED [",
                    "ERROR [",
                    "SKIPPED [",
                    "collected ",
                ],
            ),
            (
                LogFormat::Npm,
                &["npm ERR!", "npm WARN", "npm info", "npm http"],
            ),
            (
                LogFormat::Cargo,
                &[
                    "Compiling ",
                    "Finished ",
                    "Running ",
                    "warning: ",
                    "error[E",
                ],
            ),
            (LogFormat::Jest, &["PASS ", "FAIL ", "Test Suites:"]),
            (
                LogFormat::Make,
                &["make[", "make:", "gcc ", "g++ ", "clang "],
            ),
        ];

        let matchers = table
            .iter()
            .map(|(fmt, patterns)| {
                let ac = AhoCorasickBuilder::new()
                    .ascii_case_insensitive(false)
                    .match_kind(MatchKind::LeftmostFirst)
                    .build(*patterns)
                    .expect("format-detector automaton must build (static input)");
                (*fmt, ac)
            })
            .collect();
        Self { matchers }
    }

    fn detect(&self, lines: &[&str]) -> LogFormat {
        let sample: Vec<&str> = lines.iter().take(100).copied().collect();
        let mut best: Option<(LogFormat, usize)> = None;
        for (fmt, ac) in &self.matchers {
            let mut score = 0;
            for line in &sample {
                // Python's per-format inner loop counts at most ONE hit
                // per line ("for pattern in patterns: ... break"). Mirror
                // that: aho-corasick's `is_match` is sufficient.
                if ac.is_match(*line) {
                    score += 1;
                }
            }
            if score > 0 && best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((*fmt, score));
            }
        }
        best.map(|(f, _)| f).unwrap_or(LogFormat::Generic)
    }
}

// ─── Level classifier ────────────────────────────────────────────────────

/// Word-boundary aware level classifier. Replaces Python's
/// `_LEVEL_PATTERNS` regexes with a single aho-corasick scan + ASCII
/// word-boundary post-filter (same technique
/// `signals::keyword_detector` uses).
struct LevelClassifier {
    automaton: AhoCorasick,
    /// Parallel array: index of `pattern_idx` → LogLevel returned.
    levels: Vec<LogLevel>,
}

impl LevelClassifier {
    fn new() -> Self {
        // Order matters — Python checks ERROR before FAIL, and we want
        // first-match wins. AhoCorasick's MatchKind::LeftmostFirst gives
        // us pattern-order priority on left-equal matches.
        let entries: &[(LogLevel, &[&str])] = &[
            (
                LogLevel::Error,
                &[
                    "ERROR", "error", "Error", "FATAL", "fatal", "Fatal", "CRITICAL", "critical",
                ],
            ),
            (
                LogLevel::Fail,
                &["FAIL", "FAILED", "fail", "failed", "Fail", "Failed"],
            ),
            (
                LogLevel::Warn,
                &["WARN", "WARNING", "warn", "warning", "Warn", "Warning"],
            ),
            (LogLevel::Info, &["INFO", "info", "Info"]),
            (LogLevel::Debug, &["DEBUG", "debug", "Debug"]),
            (LogLevel::Trace, &["TRACE", "trace", "Trace"]),
        ];
        let mut patterns = Vec::new();
        let mut levels = Vec::new();
        for (level, words) in entries {
            for w in *words {
                patterns.push(*w);
                levels.push(*level);
            }
        }
        let automaton = AhoCorasickBuilder::new()
            .ascii_case_insensitive(false)
            // LeftmostLongest so "warning" wins over "warn" at the same
            // start position (otherwise "warn" matches first, fails the
            // word-boundary check, and the longer pattern is missed).
            .match_kind(MatchKind::LeftmostLongest)
            .build(&patterns)
            .expect("level-classifier automaton must build (static input)");
        Self { automaton, levels }
    }

    #[cfg(test)]
    fn classify(&self, line: &str) -> LogLevel {
        self.classify_with_confidence(line).0
    }

    /// Level plus whether an Error result rests only on `0 ERROR`-style
    /// matches (see `LogLine::low_confidence_error`). Each inline `\r`
    /// segment is classified on its own, so a counter ending one segment
    /// (`Retries remaining: 0\rERROR: ...`) never reads as a zero count of
    /// the next; the line takes its strongest segment.
    fn classify_with_confidence(&self, line: &str) -> (LogLevel, bool) {
        let body = line.trim_end_matches('\r');
        if !body.contains('\r') {
            let (level, low_confidence, _) = self.classify_segment(line);
            return (level, low_confidence);
        }
        // As within one segment, an explicit warning outranks a zero-count
        // ERROR in another segment, but not a genuine error or failure.
        body.split('\r')
            .map(|segment| self.classify_segment(segment))
            .max_by_key(
                |&(level, low_confidence, explicit_warn)| match (level, low_confidence) {
                    (LogLevel::Error, false) => 10,
                    (LogLevel::Fail, _) => 9,
                    (LogLevel::Warn, _) if explicit_warn => 8,
                    (LogLevel::Error, true) => 7,
                    (other, _) => level_severity(other),
                },
            )
            .map_or((LogLevel::Unknown, false), |(level, low, _)| (level, low))
    }

    /// `classify_with_confidence` for one `\r` segment, plus whether it
    /// holds an explicit warning level marker. Ambiguous matches are tracked
    /// apart from accepted ones, so a later `WARNING` cannot promote them
    /// and an accepted `FAIL` is not demoted by them.
    fn classify_segment(&self, line: &str) -> (LogLevel, bool, bool) {
        let clean = strip_ansi_csi(line);
        let line = clean.as_ref();
        let bytes = line.as_bytes();
        let mut accepted: Option<LogLevel> = None;
        let mut ambiguous_error = false;
        // A warning level marker (`WARN: ...`, `[warning]`), not a count
        // (`2 WARNING entries`) or prose (`its warning threshold`), stays a
        // warning beside a zero-count ERROR.
        let mut explicit_warn = false;
        for m in self.automaton.find_iter(line) {
            if !is_word_boundary(bytes, m.start(), m.end()) {
                continue;
            }
            let level = self.levels[m.pattern().as_usize()];
            // Guard against negated/zero counts like "0 failed", "0 errors", "no errors".
            if matches!(level, LogLevel::Error | LogLevel::Fail)
                && is_negated_error_prefix(line, m.start())
            {
                continue;
            }
            if level == LogLevel::Error
                && follows_zero(line, m.start())
                && !follows_numbered_id(line, m.start())
            {
                ambiguous_error = true;
                continue;
            }
            if level == LogLevel::Warn
                && !follows_count(line, m.start())
                && is_level_marker(line, m.start(), m.end())
            {
                explicit_warn = true;
            }
            accepted = Some(match accepted {
                Some(prev) if level_severity(prev) >= level_severity(level) => prev,
                _ => level,
            });
            if accepted == Some(LogLevel::Error) {
                break;
            }
        }
        match accepted {
            Some(level @ (LogLevel::Error | LogLevel::Fail)) => (level, false, explicit_warn),
            _ if ambiguous_error && !explicit_warn => (LogLevel::Error, true, false),
            other => (other.unwrap_or(LogLevel::Unknown), false, explicit_warn),
        }
    }
}

#[inline]
fn level_severity(level: LogLevel) -> u8 {
    match level {
        LogLevel::Error => 6,
        LogLevel::Fail => 5,
        LogLevel::Warn => 4,
        LogLevel::Info => 3,
        LogLevel::Debug => 2,
        LogLevel::Trace => 1,
        LogLevel::Unknown => 0,
    }
}

/// True when an error/fail keyword at `match_start` is immediately preceded by
/// a standalone zero count ("0 failed", "(0 errors)") or benign negation
/// ("no error", "without error"). Splits on whitespace so hyphenated
/// identifiers like `worker-0 ERROR` or timestamps like `10:00:00 ERROR` are
/// never skipped, and preserves test assertions with expected/actual contrasts
/// (e.g. `expected no error, got EOF`).
/// True when the whitespace token right before `match_start` is a standalone
/// zero (`0`, `(0`, `zero`).
fn follows_zero(line: &str, match_start: usize) -> bool {
    let last_token = line[..match_start].split_whitespace().last().unwrap_or("");
    let cleaned = last_token.trim_start_matches(['(', '[', ',', ';']);
    cleaned == "0" || cleaned.eq_ignore_ascii_case("zero")
}

/// True when the whitespace token right before `match_start` is a number
/// (`2 WARNING entries`), so the keyword names what was counted.
fn follows_count(line: &str, match_start: usize) -> bool {
    let last_token = line[..match_start].split_whitespace().last().unwrap_or("");
    let cleaned = last_token.trim_start_matches(['(', '[', ',', ';']);
    !cleaned.is_empty() && cleaned.bytes().all(|b| b.is_ascii_digit())
}

/// True when the level keyword at `start..end` is written as a level marker:
/// all caps (`WARN`), or set off by `[`/`=` before or `:`/`]` after
/// (`Warning: ...`, `[warn]`, `level=warn`), unlike prose such as `warning
/// threshold`.
fn is_level_marker(line: &str, start: usize, end: usize) -> bool {
    let keyword = &line[start..end];
    keyword.bytes().all(|b| b.is_ascii_uppercase())
        || line[..start].ends_with(['[', '='])
        || line[end..].starts_with([':', ']'])
}

/// True when the `0` before `match_start` is a numbered ID (`worker 0 ERROR`,
/// `[shard 0 FATAL`) rather than a prose count (`with 0 ERROR entries`).
fn follows_numbered_id(line: &str, match_start: usize) -> bool {
    const ID_NOUNS: [&str; 16] = [
        "worker",
        "thread",
        "shard",
        "node",
        "rank",
        "replica",
        "pod",
        "partition",
        "executor",
        "gpu",
        "cpu",
        "core",
        "task",
        "job",
        "process",
        "slot",
    ];
    let noun = line[..match_start]
        .split_whitespace()
        .rev()
        .nth(1)
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_ascii_alphanumeric());
    ID_NOUNS.iter().any(|id| noun.eq_ignore_ascii_case(id))
}

fn is_negated_error_prefix(line: &str, match_start: usize) -> bool {
    let prefix = line[..match_start].trim_end();
    if prefix.is_empty() {
        return false;
    }
    let words: Vec<&str> = prefix.split_whitespace().collect();
    let last_token = words.last().copied().unwrap_or("");
    let cleaned = last_token.trim_start_matches(['(', '[', ',', ';']);
    if follows_zero(line, match_start) {
        // A level after a numbered ID is the ID's level in any case
        // (`worker 0 error: disk full`). An explicit uppercase level token
        // after a prose `0` stays an error, at low confidence (`with 0 ERROR
        // entries`). Only lowercase count phrasing is a zero count.
        if follows_numbered_id(line, match_start) {
            return false;
        }
        let keyword_onward = &line[match_start..];
        return !["ERROR", "FATAL", "CRITICAL"]
            .iter()
            .any(|kw| keyword_onward.starts_with(kw));
    }
    if cleaned.eq_ignore_ascii_case("no") || cleaned.eq_ignore_ascii_case("without") {
        // Cancel negation when immediately preceded by an expectation cue
        // ("expected no error", "want no error"), OR when immediately preceded
        // by an actual-value cue ("got no error; want EOF") followed by a
        // nearby expectation cue after the error keyword.
        let prev_word = words
            .len()
            .checked_sub(2)
            .and_then(|idx| words.get(idx))
            .copied()
            .unwrap_or("")
            .trim_matches(|c: char| !c.is_ascii_alphanumeric());
        let is_expected_contrast = prev_word.eq_ignore_ascii_case("expected")
            || prev_word.eq_ignore_ascii_case("expect")
            || prev_word.eq_ignore_ascii_case("expecting")
            || prev_word.eq_ignore_ascii_case("want")
            || prev_word.eq_ignore_ascii_case("wanted");
        if is_expected_contrast {
            return false;
        }
        let is_actual_cue = prev_word.eq_ignore_ascii_case("got")
            || prev_word.eq_ignore_ascii_case("received")
            || prev_word.eq_ignore_ascii_case("returned");
        if is_actual_cue {
            // Skip past the matched error/fail word itself, then require an
            // immediate trailing assertion clause like `; want EOF` or `, expected EOF`
            // (so "returned no error and completed as expected" stays negated).
            let after_kw =
                line[match_start..].trim_start_matches(|c: char| c.is_ascii_alphanumeric());
            let next_clause = after_kw.trim_start_matches([';', ',', ':', ' ', '\t', '-', '(']);
            let mut clause_words = next_clause.split_whitespace();
            let mut first_after = clause_words
                .next()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if first_after.eq_ignore_ascii_case("but") {
                first_after = clause_words
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric());
            }
            if (first_after.eq_ignore_ascii_case("want")
                || first_after.eq_ignore_ascii_case("wanted")
                || first_after.eq_ignore_ascii_case("expected")
                || first_after.eq_ignore_ascii_case("expect"))
                && clause_words
                    .next()
                    .is_some_and(|tok| tok.chars().any(char::is_alphanumeric))
            {
                return false;
            }
        }
        return true;
    }
    false
}

/// Find the exact `=== RUN` line indices that belong to failed Go tests,
/// scoped per package block (`ok  \t` / `FAIL\t` resets the active map) so
/// passing runs with the same test name in another package are never promoted.
fn find_failed_go_run_indices(lines: &[&str]) -> BTreeSet<usize> {
    let mut failed_runs = BTreeSet::new();
    let mut active_runs: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("ok  \t") || trimmed.starts_with("FAIL\t") {
            active_runs.clear();
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("=== RUN") {
            if let Some(name) = rest.split_whitespace().next() {
                active_runs.insert(name, idx);
            }
        } else if let Some(rest) = trimmed.strip_prefix("--- FAIL:") {
            if let Some(name) = rest.split_whitespace().next() {
                if let Some(run_idx) = active_runs.remove(name) {
                    failed_runs.insert(run_idx);
                }
            }
        } else if let Some(rest) = trimmed
            .strip_prefix("--- PASS:")
            .or_else(|| trimmed.strip_prefix("--- SKIP:"))
        {
            if let Some(name) = rest.split_whitespace().next() {
                active_runs.remove(name);
            }
        }
    }
    failed_runs
}

/// True when any `\n`-delimited line contains a carriage return (`\r`) BEFORE
/// its trailing `\r+` terminator run (i.e. genuine progress-bar overwrites,
/// not CRLF `\r\n` or PTY double-CR `\r\r\n`).
fn has_inline_cr(content: &str) -> bool {
    content
        .split('\n')
        .any(|line| line.trim_end_matches('\r').contains('\r'))
}

/// For each `\n`-delimited line that contains inline `\r` overwrites, drop
/// only the pure progress redraws: a segment without a warning/fail/error
/// level that the next segment redraws (same words, other numbers or bar).
/// `ERROR x\rDownloading 10%\rDownloading 40%\rpermission denied` keeps the
/// error, `Downloading 40%` and the cause. Blank segments carry nothing and
/// are dropped too. Kept segments stay on one `\r`-joined line, so the line
/// count, context windows and record boundaries match the input. The trailing
/// `\r+` terminator run (CRLF, PTY `\r\r\n`) is kept as is.
fn collapse_inline_cr(content: &str, levels: &LevelClassifier) -> String {
    let mut out = String::with_capacity(content.len());
    for (idx, line) in content.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let body = line.trim_end_matches('\r');
        let segments: Vec<&str> = body.split('\r').filter(|s| !s.trim().is_empty()).collect();
        let mut kept = 0usize;
        for (i, segment) in segments.iter().enumerate() {
            let redrawn = segments
                .get(i + 1)
                .is_some_and(|next| is_progress_update_of(segment, next))
                && !matches!(
                    levels.classify_with_confidence(segment).0,
                    LogLevel::Error | LogLevel::Fail | LogLevel::Warn
                );
            if !redrawn {
                if kept > 0 {
                    out.push('\r');
                }
                out.push_str(segment);
                kept += 1;
            }
        }
        out.push_str(&line[body.len()..]);
    }
    out
}

/// True when `segment` is an earlier frame of the progress line `next`: both
/// show progress (a percentage, an `n/m` count or a bar) and carry the same
/// letters once digits, bars and punctuation are ignored (`Downloading 10%`
/// vs `Downloading 100%`). Numbers alone are not progress: `HTTP 503` then
/// `HTTP 200` are two attempts and both stay.
fn is_progress_update_of(segment: &str, next: &str) -> bool {
    let letters = |s: &str| s.chars().filter(|c| c.is_alphabetic()).collect::<String>();
    shows_progress(segment) && shows_progress(next) && letters(segment) == letters(next)
}

/// True when `segment` reads as a progress frame, on affirmative evidence
/// only: it is a bar (`[=====>`) or a curl meter row, or it ends in a whole
/// counter (`100%`, `3/10`) and is either nothing but counters or leads with
/// a progress verb (`Downloading libc: 100%`). A message that only ends in a
/// number keeps its diagnostic rank (`No space left on device (used: 100%)`,
/// `No space left on device: ../..`).
fn is_progress_frame(segment: &str) -> bool {
    let Some(last) = segment.split_whitespace().last() else {
        return false;
    };
    let uncolored = without_sgr(last);
    let token = uncolored.trim_matches(['(', ')', '[', ']']);
    let is_counter = token.strip_suffix('%').is_some_and(is_decimal)
        || token
            .split_once('/')
            .is_some_and(|(done, total)| is_decimal(done) && is_decimal(total));
    let is_bar = token.chars().all(|c| "#=█▓▒░>-.".contains(c)) && shows_progress(token);
    let words: Vec<String> = without_sgr(segment)
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphabetic())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    // The verb must lead the segment, optionally after one `label:` prefix
    // (git's `remote: Counting objects`): a verb later in the text describes
    // what failed (`No space left while updating cache (used: 100%)`).
    let first_is_label = segment
        .split_whitespace()
        .next()
        .is_some_and(|w| w.ends_with(':'));
    let lead = if first_is_label { 2 } else { 1 };
    let names_progress = words.is_empty()
        || words
            .iter()
            .take(lead)
            .any(|w| PROGRESS_VERBS.contains(&w.as_str()));
    (is_counter && names_progress) || is_bar || is_curl_meter_row(segment)
}

/// Words that announce a progress update (`Downloading`, git's `Receiving
/// objects`, `Progress:`), the evidence `is_progress_frame` needs before it
/// reads a trailing counter as a progress frame.
const PROGRESS_VERBS: &[&str] = &[
    "building",
    "cloning",
    "compiling",
    "compressing",
    "copying",
    "counting",
    "downloaded",
    "downloading",
    "extracting",
    "fetching",
    "indexing",
    "installing",
    "loading",
    "processing",
    "progress",
    "pulling",
    "pushing",
    "receiving",
    "resolving",
    "syncing",
    "transferring",
    "unpacking",
    "updating",
    "uploading",
    "verifying",
    "writing",
];

/// True for a plain decimal amount: at least one digit and at most one `.`
/// (`100`, `12.5`), so a path such as `../..` is not a number.
fn is_decimal(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && s.bytes().any(|b| b.is_ascii_digit())
        && s.bytes().filter(|b| *b == b'.').count() <= 1
}

/// `token` without ANSI color sequences (`ESC [ digits/; m`), so a colored
/// counter (`100%\x1b[0m`) still reads as a counter.
fn without_sgr(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    let mut rest = token;
    while let Some(start) = rest.find("\x1b[") {
        let after = &rest[start + 2..];
        let params = after
            .bytes()
            .take_while(|b| b.is_ascii_digit() || *b == b';')
            .count();
        if after.as_bytes().get(params) != Some(&b'm') {
            out.push_str(&rest[..start + 2]);
            rest = after;
            continue;
        }
        out.push_str(&rest[..start]);
        rest = &after[params + 1..];
    }
    out.push_str(rest);
    out
}

/// True when `segment` carries a progress indicator: `%`, a digit `/` digit
/// count (`3/10`), a bar of at least three `#`, `=`, `█`, `▓`, `▒`, `░`, or
/// a curl meter row.
fn shows_progress(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    let fraction = bytes
        .windows(3)
        .any(|w| w[0].is_ascii_digit() && w[1] == b'/' && w[2].is_ascii_digit());
    let bar = segment
        .chars()
        .collect::<Vec<_>>()
        .windows(3)
        .any(|w| w[0] == w[1] && w[1] == w[2] && "#=█▓▒░".contains(w[0]));
    segment.contains('%') || fraction || bar || is_curl_meter_row(segment)
}

/// True when `segment` is a curl meter data row: twelve columns (three
/// percentages, sizes and speeds with optional `k`/`M`/`G`/`T`/`P` units,
/// then total, spent and left times as `--:--:--` or `0:00:03`, then the
/// current speed). It has no `%`, unlike the meter header.
fn is_curl_meter_row(segment: &str) -> bool {
    let columns: Vec<&str> = segment.split_whitespace().collect();
    let is_amount = |token: &str| is_decimal(token.trim_end_matches(['k', 'M', 'G', 'T', 'P']));
    let is_time = |token: &str| {
        let parts: Vec<&str> = token.split(':').collect();
        parts.len() == 3
            && (parts.iter().all(|p| *p == "--")
                || parts.iter().enumerate().all(|(i, p)| {
                    !p.is_empty()
                        && (i == 0 || p.len() == 2)
                        && p.bytes().all(|b| b.is_ascii_digit())
                }))
    };
    columns.len() == 12
        && columns.iter().enumerate().all(|(i, column)| {
            if (8..11).contains(&i) {
                is_time(column)
            } else {
                is_amount(column)
            }
        })
}

/// Levels carried by the `\r`-separated segments of a line, for lines that
/// still hold more than one segment after `collapse_inline_cr`.
fn inline_cr_segment_levels(line: &str, levels: &LevelClassifier) -> Vec<LogLevel> {
    let body = line.trim_end_matches('\r');
    if !body.contains('\r') {
        return Vec::new();
    }
    body.split('\r')
        .map(|segment| levels.classify_with_confidence(segment).0)
        .collect()
}

fn is_word_boundary(bytes: &[u8], start: usize, end: usize) -> bool {
    let left_ok = start == 0 || !is_word_byte(bytes[start - 1]);
    let right_ok = end >= bytes.len() || !is_word_byte(bytes[end]);
    left_ok && right_ok
}

/// Strip ANSI CSI SGR/erase escape sequences (`\x1b[...m` or `\x1b[...K`) so
/// severity matching and word-boundary checks see the same visible text, even
/// when an escape splits a keyword (e.g. `WARN\x1b[01;31m\x1b[KING\x1b[m\x1b[K`).
fn strip_ansi_csi(line: &str) -> Cow<'_, str> {
    let bytes = line.as_bytes();
    if !bytes.contains(&0x1b) {
        return Cow::Borrowed(line);
    }
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            if let Some(len) = ansi_csi_end(&bytes[i..]) {
                let buf = out.get_or_insert_with(|| String::with_capacity(line.len()));
                buf.push_str(&line[last..i]);
                i += len;
                last = i;
                continue;
            }
        }
        i += 1;
    }
    match out {
        None => Cow::Borrowed(line),
        Some(mut buf) => {
            buf.push_str(&line[last..]);
            Cow::Owned(buf)
        }
    }
}

/// If `suffix` starts with an ANSI CSI SGR/erase escape sequence
/// (`\x1b[...m` or `\x1b[...K`), return its length in bytes.
fn ansi_csi_end(suffix: &[u8]) -> Option<usize> {
    if suffix.len() < 3 || suffix[0] != 0x1b || suffix[1] != b'[' {
        return None;
    }
    let mut i = 2;
    while i < suffix.len() {
        let b = suffix[i];
        if matches!(b, b'0'..=b'9' | b';' | b':') {
            i += 1;
        } else if matches!(b, b'm' | b'K') {
            return Some(i + 1);
        } else {
            return None;
        }
    }
    None
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_')
}

// ─── Stack-trace detector ──────────────────────────────────────────────

/// Hand-rolled stack-trace dispatcher. Each language flavor has its
/// own opening-marker recogniser; the state machine then continues
/// marking lines as part of the trace until a flavor-specific
/// termination rule fires OR `stack_trace_max_lines` is reached.
///
/// Bug fixed vs Python (`fixed_in_3e5_chained_exception_traces`):
/// Python terminated on any blank line, dropping mid-trace lines from
/// chained-exception traces (which embed blank lines between cause
/// groups). We only treat blank lines as terminators for flavors that
/// don't legitimately embed them.
struct StackTraceDetector;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceFlavor {
    PythonTraceback,
    Js,
    Java,
    RustError,
    /// Rust panic + `RUST_BACKTRACE` dump. Frames are `N: 0x<hex>` /
    /// `N: <symbol>` lines. (Previously misnamed `Go`, whose real panic
    /// shape — `goroutine N [state]:` + tab-indented `.go:` frames — is
    /// `GoPanic` below.)
    RustBacktrace,
    GoPanic,
    DotNet,
}

impl StackTraceDetector {
    fn flavor_for(line: &str) -> Option<TraceFlavor> {
        let trimmed = line.trim_start();
        if trimmed.starts_with("Traceback (most recent call last)")
            || Self::is_python_file_frame(trimmed)
        {
            Some(TraceFlavor::PythonTraceback)
        } else if Self::is_dotnet_opener(trimmed) {
            // Before Js/Java: a .NET `at Ns.Class.Method(...) in File.cs:line N`
            // frame also satisfies the Java `at <dotted>(` shape.
            Some(TraceFlavor::DotNet)
        } else if Self::is_js_at_frame(trimmed) {
            Some(TraceFlavor::Js)
        } else if Self::is_java_at_frame(trimmed) {
            Some(TraceFlavor::Java)
        } else if trimmed.starts_with("--> ") && Self::has_line_col_suffix(trimmed) {
            Some(TraceFlavor::RustError)
        } else if Self::is_rust_panic_opener(trimmed)
            || trimmed.starts_with("stack backtrace:")
            || Self::is_rust_backtrace_frame(line)
        {
            Some(TraceFlavor::RustBacktrace)
        } else if Self::is_go_panic_opener(line) {
            Some(TraceFlavor::GoPanic)
        } else {
            None
        }
    }

    fn is_python_file_frame(s: &str) -> bool {
        // Pattern: `File "<name>", line <N>`
        s.starts_with("File \"")
            && s.contains("\", line ")
            && s.bytes().next_back().is_some_and(|b| b.is_ascii_digit())
    }

    fn is_js_at_frame(s: &str) -> bool {
        // Pattern: `at <name>(<file>:<line>:<col>)`
        s.starts_with("at ") && s.contains('(') && s.contains(')') && Self::has_line_col_suffix(s)
    }

    fn is_java_at_frame(s: &str) -> bool {
        // Pattern: `at <package.Class.method>(`. `/` admits JPMS module
        // prefixes (`at java.base/java.util.Optional.get(...)`) and lambda
        // frames (`$$Lambda$17/0x...`) — without it, modern JDK frames fail
        // the opener re-check at the parse cap and one trace fragments into
        // several groups.
        if !s.starts_with("at ") || !s.contains('(') {
            return false;
        }
        let body = &s[3..s.find('(').unwrap_or(s.len())];
        body.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '$' | '/'))
            && !body.is_empty()
    }

    fn has_line_col_suffix(s: &str) -> bool {
        // Look for `:<digits>:<digits>` somewhere in the line (line:col).
        let bytes = s.as_bytes();
        for i in 0..bytes.len().saturating_sub(2) {
            if bytes[i] == b':' && bytes[i + 1].is_ascii_digit() {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j < bytes.len()
                    && bytes[j] == b':'
                    && bytes
                        .get(j + 1)
                        .copied()
                        .map(|b| b.is_ascii_digit())
                        .unwrap_or(false)
                {
                    return true;
                }
            }
        }
        false
    }

    fn is_rust_panic_opener(s: &str) -> bool {
        // Pattern: `thread '<name>' panicked at <loc>` (any rustc era).
        s.starts_with("thread '") && s.contains("panicked at")
    }

    fn is_go_panic_opener(line: &str) -> bool {
        // `panic: <msg>` / `fatal error: <msg>` (column 0) or a goroutine
        // header `goroutine <N> [<state>]:`.
        if line.starts_with("panic: ") || line.starts_with("fatal error: ") {
            return true;
        }
        Self::is_goroutine_header(line)
    }

    fn is_goroutine_header(line: &str) -> bool {
        let Some(rest) = line.strip_prefix("goroutine ") else {
            return false;
        };
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        digits > 0 && rest[digits..].starts_with(" [")
    }

    fn is_go_file_frame(line: &str) -> bool {
        // Tab-indented `<path>.go:<line> +0x<hex>` (the second line of each
        // goroutine frame pair).
        let Some(rest) = line.strip_prefix('\t') else {
            return false;
        };
        rest.contains(".go:") && rest.contains(" +0x")
    }

    fn is_go_call_frame(line: &str) -> bool {
        // `pkg.func(...)` / `created by pkg.func` call lines inside a
        // goroutine block (column 0, dotted symbol).
        if line.starts_with("created by ") {
            return true;
        }
        if line.starts_with([' ', '\t']) || !line.ends_with(')') {
            return false;
        }
        let Some(open) = line.find('(') else {
            return false;
        };
        let symbol = &line[..open];
        !symbol.is_empty()
            && symbol.contains('.')
            && symbol
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '/' | '*'))
    }

    fn is_dotnet_opener(s: &str) -> bool {
        s.starts_with("Unhandled exception.") || Self::is_dotnet_frame(s)
    }

    fn is_dotnet_frame(s: &str) -> bool {
        // Pattern: `at <symbol>(<args>) in <file>:line <N>` — the ` in … :line`
        // suffix is what distinguishes .NET from Java frames.
        s.starts_with("at ") && s.contains(") in ") && s.contains(":line ")
    }

    fn is_rust_backtrace_frame(s: &str) -> bool {
        // Pattern: `<digits>:<spaces>0x<hex>`
        let trimmed = s.trim_start();
        let mut chars = trimmed.chars().peekable();
        let mut saw_digit = false;
        while let Some(&c) = chars.peek() {
            if c.is_ascii_digit() {
                saw_digit = true;
                chars.next();
            } else {
                break;
            }
        }
        if !saw_digit || chars.next() != Some(':') {
            return false;
        }
        while chars.peek() == Some(&' ') {
            chars.next();
        }
        let rest: String = chars.collect();
        rest.starts_with("0x")
            && rest[2..]
                .chars()
                .take_while(|c| c.is_ascii_hexdigit())
                .count()
                > 0
    }

    /// True if `line` should end the current trace flavor's run.
    /// `lines_so_far` is how many lines the active trace has already
    /// claimed (1 = only the opener) — RustBacktrace uses it to keep the
    /// free-text panic-message line that follows `panicked at <loc>:`.
    fn terminates(flavor: TraceFlavor, line: &str, lines_so_far: usize) -> bool {
        let trimmed = line.trim_start();
        match flavor {
            TraceFlavor::PythonTraceback => {
                // Continue across blank lines (chained-exception fix)
                // and across known continuation markers (`Traceback`,
                // `File`, "During handling..."); terminate on a non-
                // indented line UNLESS it looks like the
                // `ExceptionType: message` terminator (which we keep
                // inside the trace before ending).
                let is_indented_or_blank = line.starts_with([' ', '\t']) || line.is_empty();
                let is_continuation = trimmed.starts_with("Traceback")
                    || trimmed.starts_with("File ")
                    || trimmed.starts_with("During handling")
                    || trimmed.starts_with("The above exception");
                if is_indented_or_blank || is_continuation {
                    false
                } else {
                    !trimmed.starts_with(char::is_uppercase)
                }
            }
            TraceFlavor::Js => {
                // Terminate on the first non-`at` line.
                !trimmed.starts_with("at ") && !line.is_empty()
            }
            TraceFlavor::Java => {
                // Continue across `Caused by:` / `Suppressed:` chain heads and
                // the `... N more` frame-elision summary — terminating there
                // split one chained exception into several traces, and the
                // later chain heads got dropped under `max_stack_traces`.
                let is_chain = trimmed.starts_with("Caused by:")
                    || trimmed.starts_with("Suppressed:")
                    || Self::is_java_more_summary(trimmed);
                !trimmed.starts_with("at ") && !is_chain && !line.is_empty()
            }
            TraceFlavor::DotNet => {
                // Continue across frames, inner-exception heads (`--->`),
                // separator lines (`--- End of inner exception stack trace`,
                // `--- End of stack trace from previous location`), and
                // exception-type message lines.
                if line.is_empty() {
                    return false;
                }
                let continues = trimmed.starts_with("at ")
                    || trimmed.starts_with("--->")
                    || trimmed.starts_with("--- End of")
                    || Self::is_dotnet_exception_head(trimmed);
                !continues
            }
            TraceFlavor::RustError => !trimmed.starts_with("--> ") && !line.is_empty(),
            TraceFlavor::RustBacktrace => {
                if line.is_empty() || lines_so_far == 1 {
                    // The panic message is the unindented free-text line right
                    // after the `panicked at <loc>:` opener — keep it.
                    return false;
                }
                let is_frame = trimmed.chars().next().is_some_and(|c| c.is_ascii_digit());
                let is_continuation = line.starts_with([' ', '\t'])
                    || trimmed.starts_with("stack backtrace:")
                    || trimmed.starts_with("note: run with");
                !is_frame && !is_continuation
            }
            TraceFlavor::GoPanic => {
                // A goroutine dump is blocks of `goroutine N [state]:` headers,
                // `pkg.func(...)` call lines, and tab-indented `.go:` file
                // lines, separated by blank lines. Signal lines (`[signal
                // SIGSEGV...]`) and chained `panic:` lines continue it.
                if line.is_empty() {
                    return false;
                }
                let continues = line.starts_with('\t')
                    || Self::is_goroutine_header(line)
                    || Self::is_go_call_frame(line)
                    || line.starts_with("panic: ")
                    || line.starts_with("fatal error: ")
                    || line.starts_with("[signal ");
                !continues
            }
        }
    }

    fn is_dotnet_exception_head(trimmed: &str) -> bool {
        // `System.InvalidOperationException: message` (dotted type ending in
        // Exception, then a colon).
        let Some(colon) = trimmed.find(':') else {
            return false;
        };
        let head = &trimmed[..colon];
        head.ends_with("Exception")
            && head.contains('.')
            && head
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '`' | '+'))
    }

    fn is_java_more_summary(trimmed: &str) -> bool {
        // `... 17 more`
        let Some(rest) = trimmed.strip_prefix("... ") else {
            return false;
        };
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        digits > 0 && rest[digits..].trim() == "more"
    }
}

// ─── Frame-collapse pass ───────────────────────────────────────────────

/// Result of collapsing runtime frames in an oversized stack trace.
struct CollapsedTrace {
    kept: Vec<LogLine>,
    /// Original line numbers of the dropped frames — excluded from the
    /// context-line pass so they don't ride back in as neighbors.
    dropped_indices: Vec<usize>,
}

/// True if `line` is a stack FRAME (vs. an exception message / chain head).
fn is_frame_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with("at ")
        || (trimmed.starts_with("File \"") && trimmed.contains("\", line "))
        || StackTraceDetector::is_rust_backtrace_frame(line)
        || StackTraceDetector::is_go_file_frame(line)
        || StackTraceDetector::is_go_call_frame(line)
}

/// Chain heads and inter-trace markers that must always survive a collapse.
fn is_chain_head_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with("Caused by:")
        || trimmed.starts_with("Suppressed:")
        || trimmed.starts_with("... ")
        || trimmed.starts_with("--->")
        || trimmed.starts_with("--- End of")
        || trimmed.starts_with("During handling")
        || trimmed.starts_with("The above exception")
}

/// Runtime/stdlib frame markers, split by match mode: `starts_with` on the
/// trimmed line vs. `contains` anywhere (paths and dotted symbols).
const RUNTIME_FRAME_PREFIXES: &[&str] = &[
    "at java.",
    "at jdk.",
    "at sun.",
    "at javax.",
    "at scala.",
    "at System.",
    "at Microsoft.",
    "runtime.",
    "created by runtime.",
];
const RUNTIME_FRAME_MARKERS: &[&str] = &[
    "site-packages/",
    "/usr/lib/python",
    "lib/python3.",
    "node:internal/",
    "node_modules/",
    "(internal/",
    "core::",
    "std::",
    "alloc::",
    "rust_begin_unwind",
    "__rust_",
    "/rustc/",
    "/usr/local/go/src/",
    "/libexec/src/runtime/",
];

fn is_runtime_frame(line: &str) -> bool {
    let trimmed = line.trim_start();
    RUNTIME_FRAME_PREFIXES
        .iter()
        .any(|p| trimmed.starts_with(p))
        || RUNTIME_FRAME_MARKERS.iter().any(|m| line.contains(m))
}

/// Collapse runtime frames in an oversized trace: keep every message /
/// chain-head line, the first `head_frames` frames, and up to `app_frames`
/// app-code frames; each contiguous dropped run becomes one
/// `[... N frames collapsed]` marker occupying the run's first line slot.
/// Indented continuations of a dropped frame (Python source echo) drop
/// with it.
fn collapse_trace_frames(
    stack: &[LogLine],
    head_frames: usize,
    app_frames: usize,
) -> CollapsedTrace {
    let mut kept: Vec<LogLine> = Vec::with_capacity(stack.len().min(64));
    let mut dropped_indices: Vec<usize> = Vec::new();
    let mut frames_seen = 0usize;
    let mut app_kept = 0usize;
    let mut run_start: Option<usize> = None;
    let mut run_len = 0usize;
    let mut prev_dropped = false;

    fn flush_run(kept: &mut Vec<LogLine>, run_start: &mut Option<usize>, run_len: &mut usize) {
        if let Some(ln) = run_start.take() {
            let mut marker = LogLine::new(ln, format!("      [... {run_len} frames collapsed]"));
            // Survive the score-ranked global cap: the marker stands in for
            // many lines and must not be the first thing dropped.
            marker.score = 0.8;
            marker.is_stack_trace = true;
            kept.push(marker);
            *run_len = 0;
        }
    }

    for line in stack {
        if is_frame_line(&line.content) && !is_chain_head_line(&line.content) {
            frames_seen += 1;
            let runtime = is_runtime_frame(&line.content);
            let keep = frames_seen <= head_frames || (!runtime && app_kept < app_frames);
            if keep {
                if !runtime {
                    app_kept += 1;
                }
                flush_run(&mut kept, &mut run_start, &mut run_len);
                kept.push(line.clone());
                prev_dropped = false;
            } else {
                if run_start.is_none() {
                    run_start = Some(line.line_number);
                }
                run_len += 1;
                dropped_indices.push(line.line_number);
                prev_dropped = true;
            }
        } else if prev_dropped
            && line.content.starts_with([' ', '\t'])
            && !is_chain_head_line(&line.content)
        {
            // Indented continuation of a dropped frame (source echo, `at
            // <path>` sub-line already caught as frame above).
            run_len += 1;
            dropped_indices.push(line.line_number);
        } else {
            flush_run(&mut kept, &mut run_start, &mut run_len);
            kept.push(line.clone());
            prev_dropped = false;
        }
    }
    flush_run(&mut kept, &mut run_start, &mut run_len);
    CollapsedTrace {
        kept,
        dropped_indices,
    }
}

/// Trace flavor opened by `line` or, on a line with inline `\r` overwrites,
/// by any of its segments (`Compiling 10%\rthread 'main' panicked at ...`).
fn trace_opener(line: &str) -> Option<TraceFlavor> {
    StackTraceDetector::flavor_for(line).or_else(|| {
        let body = line.trim_end_matches('\r');
        if !body.contains('\r') {
            return None;
        }
        body.split('\r').find_map(StackTraceDetector::flavor_for)
    })
}

// ─── Summary detector ──────────────────────────────────────────────────

fn is_summary_line(line: &str) -> bool {
    // Exclude Go `go test -v` per-test progress lines — they start with
    // `=== ` / `--- ` but are high-volume per-test noise, not summaries.
    if line.starts_with("=== RUN")
        || line.starts_with("=== PAUSE")
        || line.starts_with("=== CONT")
        || line.starts_with("--- PASS:")
        || line.starts_with("--- SKIP:")
    {
        return false;
    }
    // Python's _SUMMARY_PATTERNS (anchored at start of line):
    //   ^={3,}            → e.g. pytest separator
    //   ^-{3,}
    //   ^\d+ (passed|failed|skipped|error|warning)
    //   ^(Tests?|Suites?):?\s+\d+
    //   ^(TOTAL|Total|Summary)
    //   ^(Build|Compile|Test).*(succeeded|failed|complete)
    if line.starts_with("===") || line.starts_with("---") {
        return true;
    }
    // Go package-level summary lines (`ok  \tpkg\t0.812s`, `FAIL\tpkg\t1.421s`).
    if line.starts_with("ok  \t") || line.starts_with("FAIL\t") {
        return true;
    }
    let bytes = line.as_bytes();
    let leading_digits = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if leading_digits > 0 && line[leading_digits..].starts_with(' ') {
        let rest = &line[leading_digits + 1..];
        for kw in &["passed", "failed", "skipped", "error", "warning"] {
            if rest.starts_with(kw) {
                return true;
            }
        }
    }
    for prefix in &[
        "Test ", "Tests ", "Tests:", "Test:", "Suite ", "Suites ", "Suites:", "Suite:",
    ] {
        if let Some(rest) = line.strip_prefix(prefix) {
            // Need digits somewhere after the prefix.
            return rest
                .chars()
                .find(|c| !c.is_whitespace())
                .is_some_and(|c| c.is_ascii_digit());
        }
    }
    for prefix in &["TOTAL", "Total", "Summary"] {
        if line.starts_with(prefix) {
            return true;
        }
    }
    for prefix in &["Build", "Compile", "Test"] {
        if line.starts_with(prefix) {
            for outcome in &["succeeded", "failed", "complete"] {
                if line.contains(outcome) {
                    return true;
                }
            }
        }
    }
    false
}

/// What a scan of pytest's "short test summary info" sections found, keyed by
/// line number.
struct PytestShortSummary {
    /// One-line `FAILED <nodeid>` / `ERROR <nodeid>` entries -> node id.
    entries: BTreeMap<usize, String>,
    /// The `===` line closing each section, i.e. pytest's run totals
    /// (`=== 20 failed, 380 passed in 41.02s ===`).
    totals_lines: BTreeSet<usize>,
    /// The first section header, if any section was found.
    first_header: Option<usize>,
}

/// Scan for pytest's "short test summary info" sections.
///
/// A section opens on a complete `=== ... short test summary info ... ===`
/// separator (a trailing `\r` is ignored, so CRLF logs work) and closes at
/// the next `===` line or EOF, so a diagnostic line that merely mentions the
/// phrase does not open one. For `FAILED <nodeid> - <msg>` the id is the text
/// before ` - `. `parse_lines`, `select_lines` and `format_output` all use it,
/// so retention and omission naming agree on which lines are entries.
fn scan_pytest_short_summary(lines: &[&str]) -> PytestShortSummary {
    let mut scan = PytestShortSummary {
        entries: BTreeMap::new(),
        totals_lines: BTreeSet::new(),
        first_header: None,
    };
    let mut in_short_summary = false;

    for (line_number, line) in lines.iter().enumerate() {
        let recognition_line = line.strip_suffix('\r').unwrap_or(line);
        if recognition_line.starts_with("===") {
            let opens = recognition_line.ends_with("===")
                && recognition_line.contains("short test summary info");
            if opens {
                scan.first_header.get_or_insert(line_number);
            } else if in_short_summary {
                scan.totals_lines.insert(line_number);
            }
            in_short_summary = opens;
            continue;
        }
        if !in_short_summary {
            continue;
        }

        let node_id = line
            .strip_prefix("FAILED ")
            .or_else(|| line.strip_prefix("ERROR "))
            .map(|rest| rest.split_once(" - ").map_or(rest, |(id, _)| id).trim());
        if let Some(node_id) = node_id.filter(|id| !id.is_empty()) {
            scan.entries.insert(line_number, node_id.to_string());
        }
    }

    scan
}

/// Map line number -> node id for pytest's short-summary `FAILED` / `ERROR`
/// entries; see [`scan_pytest_short_summary`].
fn pytest_short_summary_entries(lines: &[&str]) -> BTreeMap<usize, String> {
    scan_pytest_short_summary(lines).entries
}

/// Lines the global cap must keep while a pytest short summary competes for
/// it: each section's totals line and the first `E ` assertion line before
/// the summary. Short-summary entries win equal-score ties, so without this
/// reserve a long summary crowds out the run totals and every error message.
fn pytest_cap_reserve(log_lines: &[LogLine], scan: &PytestShortSummary) -> BTreeSet<usize> {
    let mut reserved = scan.totals_lines.clone();
    let first_error_detail = log_lines
        .iter()
        .take_while(|line| scan.first_header.map_or(true, |h| line.line_number < h))
        .find(|line| line.content.starts_with("E "));
    if let Some(line) = first_error_detail {
        reserved.insert(line.line_number);
    }
    reserved
}

/// Extract an exception-type / error-code label from a single line, if the
/// line looks like an exception header or error declaration. Conservative:
/// returns `None` rather than guessing on ambiguous lines, so a generic log
/// line like `ERROR: something failed` (all-caps `ERROR`, not a language
/// exception name) is deliberately excluded — `ends_with("Error")` is a
/// case-sensitive suffix check that `"ERROR"` fails.
///
/// Covers two shapes seen in practice:
/// - Python: `KeyError: 'port'` / pytest's `E       KeyError: 'port'`
/// - Rust/cargo: `error[E0425]: cannot find value ...`
fn extract_error_label(line: &str) -> Option<String> {
    let trimmed = line.trim();

    if let Some(rest) = trimmed.strip_prefix("error[") {
        if let Some(end) = rest.find(']') {
            let code = &rest[..end];
            if !code.is_empty() && code.chars().all(|c| c.is_ascii_alphanumeric()) {
                return Some(code.to_string());
            }
        }
    }

    let after_marker = trimmed
        .strip_prefix("E ")
        .map(str::trim_start)
        .unwrap_or(trimmed);
    let colon = after_marker.find(':')?;
    let head = &after_marker[..colon];
    let looks_like_exception_type = !head.is_empty()
        && head
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        && head.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && (head.ends_with("Error") || head.ends_with("Exception") || head.ends_with("Warning"));
    looks_like_exception_type.then(|| head.to_string())
}

/// Extract a source file name referenced by a single line, if any, via the
/// common `File "..."` (Python) or `--> file:line:col` (Rust/cargo, also
/// covers similar `at f (file:line:col)` shapes) patterns.
fn extract_source_file(line: &str) -> Option<String> {
    let trimmed = line.trim();

    if let Some(rest) = trimmed.strip_prefix("File \"") {
        if let Some(end) = rest.find('"') {
            return Some(rest[..end].to_string());
        }
    }

    let arrow = trimmed.find("--> ")?;
    let rest = &trimmed[arrow + 4..];
    let file_part = rest.split(':').next().unwrap_or("");
    (!file_part.is_empty() && file_part.contains('.')).then(|| file_part.to_string())
}

/// Summarize what got dropped: distinct exception-type/error-code labels
/// and distinct source files referenced by the lines in `all_lines` that
/// are NOT present (by `line_number`) in `selected`, excluding any label or
/// file that is *also* extractable from a kept line — those are already
/// visible in the surviving text, so restating them would describe nothing
/// retrieval could add. `BTreeSet` keeps the output deterministic (same
/// input -> same marker text, no `HashMap` iteration-order dependence).
///
/// Returns `""` when nothing extractable was found — callers append this
/// directly after the lines-compressed count, so an empty descriptor
/// leaves the marker exactly as it was before this was added.
fn summarize_omitted(all_lines: &[LogLine], selected: &[LogLine]) -> String {
    let kept: BTreeSet<usize> = selected.iter().map(|l| l.line_number).collect();

    let mut kept_error_types: BTreeSet<String> = BTreeSet::new();
    let mut kept_files: BTreeSet<String> = BTreeSet::new();
    for line in selected {
        if let Some(label) = extract_error_label(&line.content) {
            kept_error_types.insert(label);
        }
        if let Some(file) = extract_source_file(&line.content) {
            kept_files.insert(file);
        }
    }

    let mut error_types: BTreeSet<String> = BTreeSet::new();
    let mut files: BTreeSet<String> = BTreeSet::new();
    for line in all_lines {
        if kept.contains(&line.line_number) {
            continue;
        }
        if let Some(label) = extract_error_label(&line.content) {
            if !kept_error_types.contains(&label) {
                error_types.insert(label);
            }
        }
        if let Some(file) = extract_source_file(&line.content) {
            if !kept_files.contains(&file) {
                files.insert(file);
            }
        }
    }

    let mut parts: Vec<String> = Vec::new();
    if !files.is_empty() {
        parts.push(format!(
            "{} file{}",
            files.len(),
            if files.len() == 1 { "" } else { "s" }
        ));
    }
    if !error_types.is_empty() {
        const MAX_NAMES_SHOWN: usize = 5;
        let names: Vec<&str> = error_types
            .iter()
            .take(MAX_NAMES_SHOWN)
            .map(String::as_str)
            .collect();
        let overflow = if error_types.len() > MAX_NAMES_SHOWN {
            ", ..."
        } else {
            ""
        };
        parts.push(format!(
            "{} exception type{} ({}{})",
            error_types.len(),
            if error_types.len() == 1 { "" } else { "s" },
            names.join(", "),
            overflow
        ));
    }

    if parts.is_empty() {
        String::new()
    } else {
        format!(": {}", parts.join(", "))
    }
}

// ─── Compressor ─────────────────────────────────────────────────────────

pub struct LogCompressor {
    config: LogCompressorConfig,
    formats: FormatDetector,
    levels: LevelClassifier,
}

impl LogCompressor {
    pub fn new(config: LogCompressorConfig) -> Self {
        Self {
            config,
            formats: FormatDetector::new(),
            levels: LevelClassifier::new(),
        }
    }

    pub fn config(&self) -> &LogCompressorConfig {
        &self.config
    }

    pub fn compress(&self, content: &str, bias: f64) -> (LogCompressionResult, LogCompressorStats) {
        self.compress_with_store(content, bias, None)
    }

    pub fn compress_with_store(
        &self,
        content: &str,
        bias: f64,
        store: Option<&dyn CcrStore>,
    ) -> (LogCompressionResult, LogCompressorStats) {
        self.compress_with_ccr_source(content, bias, store, content)
    }

    /// Like [`Self::compress_with_store`], but the CCR entry and its
    /// hash come from `ccr_source` rather than `content`. Use when
    /// `content` is a derived form of the original (e.g. after a
    /// reformat) and retrieval must return the original.
    pub fn compress_with_ccr_source(
        &self,
        content: &str,
        bias: f64,
        store: Option<&dyn CcrStore>,
        ccr_source: &str,
    ) -> (LogCompressionResult, LogCompressorStats) {
        let mut stats = LogCompressorStats::default();
        // Drop terminal progress-bar redraws (`foo 10%\rfoo 100%` keeps `foo 100%`)
        // in place: no line is added or removed, and CRLF (`\r\n`) endings stay.
        let cleaned_owned: String;
        let effective_content: &str = if has_inline_cr(content) {
            cleaned_owned = collapse_inline_cr(content, &self.levels);
            &cleaned_owned
        } else {
            content
        };
        let lines: Vec<&str> = effective_content.split('\n').collect();
        let original_line_count = lines.len();

        if original_line_count < self.config.min_lines_for_ccr {
            // Match Python: short logs return verbatim.
            return (
                LogCompressionResult {
                    compressed: content.to_string(),
                    original: content.to_string(),
                    original_line_count,
                    compressed_line_count: original_line_count,
                    format_detected: LogFormat::Generic,
                    compression_ratio: 1.0,
                    cache_key: None,
                    stats: BTreeMap::new(),
                },
                stats,
            );
        }

        let format = self.formats.detect(&lines);
        stats.format = Some(format);

        let log_lines = self.parse_lines(&lines);

        let selected = self.select_lines(&log_lines, bias, &mut stats);

        let (compressed_body, output_stats) = self.format_output(&selected, &log_lines);
        let mut compressed = compressed_body;
        let ratio = compressed.len() as f64 / content.len().max(1) as f64;

        let mut cache_key = None;
        if self.config.enable_ccr {
            if ratio >= self.config.min_compression_ratio_for_ccr {
                if stats.unclassified_fallback {
                    // The fallback excerpt is too large to emit a retrieval
                    // marker, so the lines it left out could not be fetched
                    // back. Unclassified lines carry no severity to tell
                    // which of them matter, so keep the whole log.
                    stats.ccr_skip_reason =
                        Some("fallback excerpt above ccr ratio; returned verbatim");
                    // Whole-input counts still describe the input; only the
                    // selection changed, and now every line is kept.
                    let mut verbatim_stats = output_stats;
                    verbatim_stats.insert("selected".into(), original_line_count as u64);
                    return (
                        LogCompressionResult {
                            compressed: content.to_string(),
                            original: content.to_string(),
                            original_line_count,
                            compressed_line_count: original_line_count,
                            format_detected: format,
                            compression_ratio: 1.0,
                            cache_key: None,
                            stats: verbatim_stats,
                        },
                        stats,
                    );
                }
                stats.ccr_skip_reason = Some("compression ratio too high");
            } else if let Some(store) = store {
                let key = md5_hex_24(ccr_source);
                store.put(&key, ccr_source);
                // Descriptive so the reader/agent can tell whether the
                // dropped content is relevant before deciding whether to
                // retrieve it (rather than just "how much" vanished).
                let descriptor = summarize_omitted(&log_lines, &selected);
                let marker = format!(
                    "\n[{} lines compressed to {}{}. Retrieve more: hash={}]",
                    original_line_count,
                    selected.len(),
                    descriptor,
                    key
                );
                compressed.push_str(&marker);
                cache_key = Some(key);
                stats.ccr_emitted = true;
            } else {
                stats.ccr_skip_reason = Some("no store provided");
            }
        } else {
            stats.ccr_skip_reason = Some("ccr disabled in config");
        }

        let result = LogCompressionResult {
            compressed,
            original: content.to_string(),
            original_line_count,
            compressed_line_count: selected.len(),
            format_detected: format,
            compression_ratio: ratio,
            cache_key,
            stats: output_stats,
        };
        (result, stats)
    }

    // ─── Stage helpers (also used by tests + Python adapter) ───────────

    pub fn detect_format(&self, lines: &[&str]) -> LogFormat {
        self.formats.detect(lines)
    }

    pub fn parse_lines(&self, lines: &[&str]) -> Vec<LogLine> {
        let mut out: Vec<LogLine> = Vec::with_capacity(lines.len());
        let mut active: Option<TraceFlavor> = None;
        let mut trace_lines = 0usize;
        let short_summary_entries = pytest_short_summary_entries(lines);
        // Associate each `--- FAIL: <TestName>` with its matching `=== RUN` line
        // within the same Go package block so passing runs in other packages are
        // never promoted, and keep the anchor score low (0.05) so failure
        // diagnostics outrank `=== RUN` headers under binding line caps.
        let failed_go_run_indices = find_failed_go_run_indices(lines);

        for (i, line) in lines.iter().enumerate() {
            let mut entry = LogLine::new(i, *line);
            (entry.level, entry.low_confidence_error) = self.levels.classify_with_confidence(line);
            let is_failed_go_run = failed_go_run_indices.contains(&i);
            entry.is_summary = is_summary_line(line) || short_summary_entries.contains_key(&i);
            if is_failed_go_run {
                entry.is_summary = true;
            }

            // Stack-trace state machine: open on a new flavor match, then
            // mark subsequent lines until the flavor terminates or we hit
            // `stack_trace_max_lines`.
            if let Some(flavor) = active {
                if trace_lines >= self.config.stack_trace_max_lines
                    || StackTraceDetector::terminates(flavor, line, trace_lines)
                {
                    let cap_hit = trace_lines >= self.config.stack_trace_max_lines;
                    active = None;
                    trace_lines = 0;
                    // Re-check the current line against opener — chained
                    // traces start a new flavor on the same line that
                    // terminated the previous one.
                    if let Some(new_flavor) = trace_opener(line) {
                        active = Some(new_flavor);
                        trace_lines = 1;
                        entry.is_stack_trace = true;
                    } else if cap_hit && !StackTraceDetector::terminates(flavor, line, 2) {
                        // Cap hit mid-trace on a line that is not an opener
                        // by itself but still continues the active flavor
                        // (goroutine file frames, Python source echoes,
                        // blank separators). Keep marking so the selection
                        // stage sees one contiguous trace and the frame
                        // collapse — not arbitrary cap alignment — decides
                        // what survives.
                        active = Some(flavor);
                        trace_lines = 1;
                        entry.is_stack_trace = true;
                    }
                } else {
                    entry.is_stack_trace = true;
                    trace_lines += 1;
                }
            } else if let Some(flavor) = trace_opener(line) {
                active = Some(flavor);
                trace_lines = 1;
                entry.is_stack_trace = true;
            }

            entry.score = score_log_line(&entry);
            if is_failed_go_run {
                // Keep as a context anchor with score below unlabeled diagnostics
                // (0.1) so RUN headers never displace failure messages under a cap.
                entry.score = 0.05;
            }
            out.push(entry);
        }
        out
    }

    /// Per-line scoring. Pure function exposed for the Python shim.
    pub fn score_line(&self, line: &LogLine) -> f32 {
        score_log_line(line)
    }

    pub fn select_lines(
        &self,
        log_lines: &[LogLine],
        bias: f64,
        stats: &mut LogCompressorStats,
    ) -> Vec<LogLine> {
        let all_strings: Vec<&str> = log_lines.iter().map(|l| l.content.as_str()).collect();
        let short_summary = scan_pytest_short_summary(&all_strings);
        let short_summary_entries = &short_summary.entries;
        let adaptive_max =
            compute_optimal_k(&all_strings, bias, 10, Some(self.config.max_total_lines));

        // Single pass to categorize (Python does 4).
        let mut errors: Vec<LogLine> = Vec::new();
        let mut low_confidence_errors: Vec<LogLine> = Vec::new();
        let mut fails: Vec<LogLine> = Vec::new();
        let mut warnings: Vec<LogLine> = Vec::new();
        let mut summaries: Vec<LogLine> = Vec::new();
        let mut stack_traces: Vec<Vec<LogLine>> = Vec::new();
        let mut current_stack: Vec<LogLine> = Vec::new();

        for line in log_lines {
            match line.level {
                LogLevel::Error if line.low_confidence_error => {
                    low_confidence_errors.push(line.clone())
                }
                LogLevel::Error => errors.push(line.clone()),
                LogLevel::Fail => fails.push(line.clone()),
                LogLevel::Warn => warnings.push(line.clone()),
                _ => {}
            }
            if line.is_stack_trace {
                current_stack.push(line.clone());
            } else if !current_stack.is_empty() {
                stack_traces.push(std::mem::take(&mut current_stack));
            }
            if line.is_summary {
                summaries.push(line.clone());
            }
        }
        if !current_stack.is_empty() {
            stack_traces.push(current_stack);
        }
        stats.stack_traces_seen = stack_traces.len();

        let mut selected: BTreeSet<LogLine> = BTreeSet::new();
        // BTreeSet sorts by line_number (the only field in PartialOrd).
        // Insertion is deterministic and supports the final
        // line-number-ordered output without an extra sort pass.
        let _ = (); // appease style; the BTreeSet ordering relies on Ord impl below.

        let genuine_errors = self.select_with_first_last(&errors, self.config.max_errors);
        // Low-confidence errors only fill quota that genuine errors left unused.
        // Endpoint retention can return more than max_errors, so saturate and
        // cap the low-confidence pick at the spare quota.
        let low_confidence_quota = self.config.max_errors.saturating_sub(genuine_errors.len());
        for line in genuine_errors {
            selected.insert(line);
        }
        if low_confidence_quota > 0 {
            for line in self
                .select_with_first_last(&low_confidence_errors, low_confidence_quota)
                .into_iter()
                .take(low_confidence_quota)
            {
                selected.insert(line);
            }
        }
        let picked_fails = self.select_with_first_last(&fails, self.config.max_errors);
        let mut spare_fails = self.config.max_errors.saturating_sub(picked_fails.len());
        for line in picked_fails {
            selected.insert(line);
        }

        let warnings = if self.config.dedupe_warnings {
            let dedup_warnings = self.dedupe_similar(warnings);
            stats.warnings_dropped_by_dedupe = warnings_dropped(log_lines, &dedup_warnings);
            dedup_warnings
        } else {
            warnings
        };
        let mut spare_warnings = self.config.max_warnings.saturating_sub(warnings.len());
        for line in warnings.into_iter().take(self.config.max_warnings) {
            selected.insert(line);
        }

        // A line ranks by its highest level, but a lower-level `\r` segment on
        // it (`ERROR retrying\rWARN: read-only mode`) may claim that level's
        // spare quota, so it never displaces a line kept by its own level.
        // It is capped at the admitting level's score, so under the global
        // line cap it cannot evict an error the error quota picked.
        for line in log_lines {
            if spare_fails == 0 && spare_warnings == 0 {
                break;
            }
            for level in inline_cr_segment_levels(&line.content, &self.levels) {
                let spare = match level {
                    LogLevel::Fail if line.level == LogLevel::Error => &mut spare_fails,
                    LogLevel::Warn if matches!(line.level, LogLevel::Error | LogLevel::Fail) => {
                        &mut spare_warnings
                    }
                    _ => continue,
                };
                if *spare > 0 && !selected.contains(line) {
                    *spare -= 1;
                    let as_admitted = LogLine {
                        level,
                        low_confidence_error: false,
                        ..line.clone()
                    };
                    let mut admitted = line.clone();
                    admitted.score = score_log_line(&as_admitted).min(line.score);
                    selected.insert(admitted);
                }
            }
        }

        let mut collapsed_frame_indices: BTreeSet<usize> = BTreeSet::new();
        for stack in stack_traces.iter().take(self.config.max_stack_traces) {
            stats.stack_traces_kept += 1;
            if self.config.collapse_runtime_frames
                && stack.len() > self.config.stack_trace_max_lines
            {
                let collapsed = collapse_trace_frames(
                    stack,
                    self.config.trace_head_frames,
                    self.config.trace_app_frames,
                );
                stats.runtime_frames_collapsed += collapsed.dropped_indices.len();
                collapsed_frame_indices.extend(collapsed.dropped_indices);
                for line in collapsed
                    .kept
                    .into_iter()
                    .take(self.config.stack_trace_max_lines)
                {
                    selected.insert(line);
                }
            } else {
                for line in stack.iter().take(self.config.stack_trace_max_lines) {
                    selected.insert(line.clone());
                }
            }
        }

        if self.config.keep_summary_lines {
            for line in summaries {
                selected.insert(line);
            }
        }

        // Nothing above matched: no ERROR/FAIL/WARN line, trace or summary.
        // Selecting nothing would compress the whole log away, including a
        // failure reported in words the level classifier does not know
        // ("Killed", "Segmentation fault (core dumped)", "npm ERR!",
        // "permission denied"). Keep the unclassified lines that stand out.
        let mut fallback_numbers: BTreeSet<usize> = BTreeSet::new();
        let mut line_cap = adaptive_max;
        if selected.is_empty() {
            // `compute_optimal_k` never goes below its minimum of 10, even
            // when `max_total_lines` is smaller. Lines kept by the fallback
            // were not kept before, so they honour the configured cap.
            line_cap = adaptive_max.min(self.config.max_total_lines);
            // Cap here, while candidates are still ranked by rarity: the
            // global cap below orders reserved lines by position, so more
            // reserved lines than it keeps would lose the rarest one.
            let cap = self.config.max_errors.min(line_cap);
            for line in self.select_unclassified_outliers(log_lines, cap) {
                fallback_numbers.insert(line.line_number);
                selected.insert(line);
            }
            stats.unclassified_fallback = !fallback_numbers.is_empty();
        }

        // Add context lines around every selected entry.
        let selected_indices: BTreeSet<usize> = selected.iter().map(|l| l.line_number).collect();
        let mut context_indices: BTreeSet<usize> = BTreeSet::new();
        for &idx in &selected_indices {
            let lo = idx.saturating_sub(self.config.error_context_lines);
            let hi = (idx + self.config.error_context_lines + 1).min(log_lines.len());
            for i in lo..hi {
                if i != idx {
                    context_indices.insert(i);
                }
            }
        }
        for idx in context_indices {
            // Deliberately-collapsed runtime frames must not ride back in as
            // "context" around the kept frames — that would undo the collapse.
            if !selected_indices.contains(&idx)
                && idx < log_lines.len()
                && !collapsed_frame_indices.contains(&idx)
            {
                selected.insert(log_lines[idx].clone());
            }
        }

        let mut ordered: Vec<LogLine> = selected.into_iter().collect();
        if ordered.len() > line_cap {
            let mut reserved =
                if self.config.keep_summary_lines && !short_summary_entries.is_empty() {
                    pytest_cap_reserve(log_lines, &short_summary)
                } else {
                    BTreeSet::new()
                };
            // Context lines score the same as the outliers they surround;
            // reserve the outliers so the cap trims context, not them.
            reserved.extend(fallback_numbers.iter().copied());
            for line in log_lines
                .iter()
                .filter(|l| reserved.contains(&l.line_number))
            {
                if !ordered
                    .iter()
                    .any(|kept| kept.line_number == line.line_number)
                {
                    ordered.push(line.clone());
                }
            }
            stats.lines_dropped_by_global_cap += ordered.len() - line_cap;
            // Sort reserved lines first, then by score desc; take top line_cap,
            // restore line order.
            ordered.sort_by(|a, b| {
                reserved
                    .contains(&b.line_number)
                    .cmp(&reserved.contains(&a.line_number))
                    .then_with(|| {
                        b.score
                            .partial_cmp(&a.score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| {
                        if self.config.keep_summary_lines {
                            short_summary_entries
                                .contains_key(&b.line_number)
                                .cmp(&short_summary_entries.contains_key(&a.line_number))
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    })
                    .then_with(|| a.line_number.cmp(&b.line_number))
            });
            ordered.truncate(line_cap);
            ordered.sort_by_key(|l| l.line_number);
        }
        ordered
    }

    /// Unclassified lines whose shape is rare in the log, rarest first and
    /// then latest first, at most `cap` of them, returned in line order. A
    /// shape is rare when it occurs on at most a tenth of the lines (and at
    /// least once); that bounds each shape, while `cap` bounds the total.
    ///
    /// The shape ignores digits, so the repeated lines of a progress or
    /// request log share one shape and do not qualify, while a failure that
    /// repeats a few times (three `Killed` lines) still does. When every
    /// line is distinct, the cap keeps the end of the output, where a
    /// command reports how it finished. When no shape is rare (a log made
    /// only of progress lines, or only of `Killed`), shape cannot tell noise
    /// from failure, so the last unclassified line is kept for the same
    /// reason.
    fn select_unclassified_outliers(&self, log_lines: &[LogLine], cap: usize) -> Vec<LogLine> {
        // Only unclassified lines need a shape: the level comes from the
        // words of a line, which the shape keeps, so an unclassified line
        // never shares a shape with a classified one. A labeled line with an
        // unlabeled `\r` segment also counts, ranked by the shape of that
        // segment alone, so an `INFO` frame cannot hide the cause after it
        // (`INFO Checking cache\rNo space left on device`). When that text is
        // only progress frames (`Downloading libc: 100%\rINFO Cached libc`),
        // it ranks below every diagnostic candidate.
        let unclassified: Vec<(&LogLine, String, bool)> = log_lines
            .iter()
            .filter_map(|l| {
                let (shape, progress_only) = if l.level == LogLevel::Unknown {
                    (line_shape(&l.content), false)
                } else {
                    let body = l.content.trim_end_matches('\r');
                    if !body.contains('\r') {
                        return None;
                    }
                    let causes: Vec<&str> = body
                        .split('\r')
                        .filter(|segment| {
                            self.levels.classify_with_confidence(segment).0 == LogLevel::Unknown
                        })
                        .collect();
                    let progress_only = causes.iter().all(|segment| is_progress_frame(segment));
                    (line_shape(&causes.join(" ")), progress_only)
                };
                (!shape.is_empty()).then_some((l, shape, progress_only))
            })
            .collect();
        let mut counts: HashMap<&str, usize> = HashMap::with_capacity(unclassified.len());
        for (_, shape, _) in &unclassified {
            *counts.entry(shape.as_str()).or_insert(0) += 1;
        }
        let rare_limit = (log_lines.len() / 10).max(1);
        // Rank by (progress only, count, latest first) on references; clone
        // only what is kept.
        let mut ranked: Vec<(bool, usize, &LogLine)> = unclassified
            .iter()
            .filter_map(|(line, shape, progress_only)| {
                let count = counts[shape.as_str()];
                (count <= rare_limit).then_some((*progress_only, count, *line))
            })
            .collect();
        if ranked.is_empty() {
            if let Some((last, _, _)) = unclassified.last() {
                ranked.push((false, 0, *last));
            }
        }
        ranked.sort_by_key(|(progress_only, count, line)| {
            (*progress_only, *count, std::cmp::Reverse(line.line_number))
        });
        ranked.truncate(cap);
        let mut outliers: Vec<LogLine> = ranked
            .into_iter()
            .map(|(_, _, line)| line.clone())
            .collect();
        outliers.sort_by_key(|l| l.line_number);
        outliers
    }

    pub fn select_with_first_last(&self, lines: &[LogLine], max_count: usize) -> Vec<LogLine> {
        if lines.len() <= max_count {
            return lines.to_vec();
        }
        let mut out: Vec<LogLine> = Vec::with_capacity(max_count);
        let mut seen: BTreeSet<usize> = BTreeSet::new();
        let push = |line: LogLine, out: &mut Vec<LogLine>, seen: &mut BTreeSet<usize>| {
            if seen.insert(line.line_number) {
                out.push(line);
            }
        };
        if self.config.keep_first_error {
            push(lines[0].clone(), &mut out, &mut seen);
        }
        if self.config.keep_last_error {
            let last = lines.last().unwrap().clone();
            push(last, &mut out, &mut seen);
        }
        // Fill remaining with highest-scoring entries in descending score order.
        let remaining = max_count.saturating_sub(out.len());
        if remaining > 0 {
            let mut by_score = lines.to_vec();
            by_score.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.line_number.cmp(&b.line_number))
            });
            for line in by_score.into_iter() {
                if !seen.contains(&line.line_number) {
                    push(line, &mut out, &mut seen);
                    if out.len() >= max_count {
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn dedupe_similar(&self, lines: Vec<LogLine>) -> Vec<LogLine> {
        // Conservative dedupe (fixed_in_3e5_dedupe_preserves_distinct_messages):
        // Python normalised digits/paths/hex everywhere in the line, which
        // collapsed segfaults at different addresses or test failures with
        // different IDs. Rust normaliser preserves the *message prefix*
        // (everything before the first `:` or `=`), so two distinct error
        // categories don't accidentally merge.
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut out: Vec<LogLine> = Vec::with_capacity(lines.len());
        for line in lines {
            let key = normalize_for_dedupe(&line.content);
            if seen.insert(key) {
                out.push(line);
            }
        }
        out
    }

    pub fn format_output(
        &self,
        selected: &[LogLine],
        all_lines: &[LogLine],
    ) -> (String, BTreeMap<String, u64>) {
        let all_strings: Vec<&str> = all_lines.iter().map(|l| l.content.as_str()).collect();
        let short_summary_entries = pytest_short_summary_entries(&all_strings);
        let selected_numbers: BTreeSet<usize> =
            selected.iter().map(|line| line.line_number).collect();
        let omitted_short_summary_ids: Vec<&str> = short_summary_entries
            .iter()
            .filter(|(line_number, _)| !selected_numbers.contains(line_number))
            .map(|(_, node_id)| node_id.as_str())
            .collect();
        let mut stats: BTreeMap<String, u64> = BTreeMap::new();
        stats.insert("errors".into(), count_level(all_lines, LogLevel::Error));
        stats.insert("fails".into(), count_level(all_lines, LogLevel::Fail));
        stats.insert("warnings".into(), count_level(all_lines, LogLevel::Warn));
        stats.insert("info".into(), count_level(all_lines, LogLevel::Info));
        stats.insert("total".into(), all_lines.len() as u64);
        stats.insert("selected".into(), selected.len() as u64);

        let mut output: Vec<String> = selected.iter().map(|l| l.content.clone()).collect();

        let omitted = all_lines.len().saturating_sub(selected.len());
        if omitted > 0 {
            // Keep public stats as input totals; describe only dropped identities here.
            let mut omitted_levels = [0u64; 4];
            for line in all_lines {
                if selected_numbers.contains(&line.line_number) {
                    continue;
                }
                match line.level {
                    LogLevel::Error => omitted_levels[0] += 1,
                    LogLevel::Fail => omitted_levels[1] += 1,
                    LogLevel::Warn => omitted_levels[2] += 1,
                    LogLevel::Info => omitted_levels[3] += 1,
                    _ => {}
                }
            }
            let mut summary_parts: Vec<String> = Vec::new();
            for (label, n) in [
                ("ERROR", omitted_levels[0]),
                ("FAIL", omitted_levels[1]),
                ("WARN", omitted_levels[2]),
                ("INFO", omitted_levels[3]),
            ] {
                if n > 0 {
                    summary_parts.push(format!("{} {}", n, label));
                }
            }
            let omitted_names = if omitted_short_summary_ids.is_empty() {
                String::new()
            } else {
                let shown = omitted_short_summary_ids
                    .iter()
                    .take(5)
                    .copied()
                    .collect::<Vec<_>>()
                    .join(", ");
                let overflow = omitted_short_summary_ids.len().saturating_sub(5);
                if overflow > 0 {
                    format!("; omitted: {shown}, +{overflow} more")
                } else {
                    format!("; omitted: {shown}")
                }
            };
            if summary_parts.is_empty() {
                output.push(format!("[{} lines omitted{}]", omitted, omitted_names));
            } else {
                output.push(format!(
                    "[{} lines omitted: {}{}]",
                    omitted,
                    summary_parts.join(", "),
                    omitted_names
                ));
            }
        }
        (output.join("\n"), stats)
    }
}

/// A line with every run of ASCII digits replaced by `0` and surrounding
/// whitespace trimmed, so lines that differ only in counters, timestamps or
/// ids share a shape.
fn line_shape(content: &str) -> String {
    let mut shape = String::with_capacity(content.len());
    let mut in_digits = false;
    for ch in content.trim().chars() {
        if ch.is_ascii_digit() {
            if !in_digits {
                shape.push('0');
            }
            in_digits = true;
        } else {
            shape.push(ch);
            in_digits = false;
        }
    }
    shape
}

fn count_level(lines: &[LogLine], level: LogLevel) -> u64 {
    lines.iter().filter(|l| l.level == level).count() as u64
}

fn warnings_dropped(all: &[LogLine], deduped: &[LogLine]) -> usize {
    let original_warnings = all.iter().filter(|l| l.level == LogLevel::Warn).count();
    original_warnings.saturating_sub(deduped.len())
}

// We need BTreeSet ordering on LogLine; wrap insertion ordering by
// line_number (Eq/Hash already match, so PartialOrd/Ord by
// line_number is consistent).
impl PartialOrd for LogLine {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for LogLine {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.line_number.cmp(&other.line_number)
    }
}

fn score_log_line(line: &LogLine) -> f32 {
    let level_score: f32 = match line.level {
        LogLevel::Error | LogLevel::Fail => 1.0,
        LogLevel::Warn => 0.5,
        LogLevel::Info | LogLevel::Unknown => 0.1,
        LogLevel::Debug => 0.05,
        LogLevel::Trace => 0.02,
    };
    let stack_boost: f32 = if line.is_stack_trace { 0.3 } else { 0.0 };
    let summary_boost: f32 = if line.is_summary { 0.4 } else { 0.0 };
    if line.low_confidence_error {
        // Above routine lines, below every genuine error (which scores 1.0).
        return (0.6 + stack_boost + summary_boost).min(0.9_f32);
    }
    (level_score + stack_boost + summary_boost).min(1.0_f32)
}

/// Conservative normalizer for warning dedup. Preserves message prefix
/// (everything before the first `:` or `=`) verbatim; only normalizes
/// the trailing variable region (digits, hex addresses, paths).
///
/// fixed_in_3e5: Python's `_dedupe_similar` blanket-normalised the
/// whole line, collapsing distinct error messages that happened to
/// share the trailing variable shape. Splitting on the first `:` or
/// `=` keeps the message identifier intact so segfault and heap
/// overflow at different addresses stay distinct entries.
fn normalize_for_dedupe(content: &str) -> String {
    let split_at = content.find([':', '=']).unwrap_or(content.len());
    let prefix = &content[..split_at];
    let suffix = &content[split_at..];

    // Same three substitutions Python uses, applied only to the
    // suffix. Pre-compiled once via `OnceLock` to avoid per-call
    // regex compile cost (Python had this anti-pattern inside its
    // hot loop).
    let digit_re = digit_regex();
    let hex_re = hex_regex();
    let path_re = path_regex();

    let stage1 = digit_re.replace_all(suffix, "N");
    let stage2 = hex_re.replace_all(&stage1, "ADDR");
    let stage3 = path_re.replace_all(&stage2, "/PATH/");
    format!("{}{}", prefix, stage3)
}

fn digit_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"\d+").expect("static regex must compile"))
}

fn hex_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"0x[0-9a-fA-F]+").expect("static regex must compile"))
}

fn path_regex() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"/[\w/]+/").expect("static regex must compile"))
}

fn md5_hex_24(s: &str) -> String {
    let mut hasher = Md5::new();
    hasher.update(s.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(32);
    for b in digest {
        hex.push_str(&format!("{:02x}", b));
    }
    hex.truncate(24);
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccr::InMemoryCcrStore;

    fn cmp() -> LogCompressor {
        LogCompressor::new(LogCompressorConfig::default())
    }

    fn pytest_failure_log(failure_count: usize, mixed: bool) -> Vec<String> {
        let mut lines = (0..50)
            .map(|i| format!("setup output line {i}"))
            .collect::<Vec<_>>();
        lines.push(
            "=========================== short test summary info ==========================="
                .into(),
        );
        for i in 0..failure_count {
            let status = if mixed && i % 4 == 0 {
                "ERROR"
            } else {
                "FAILED"
            };
            let suffix = if i % 3 == 0 {
                " - AssertionError: expected value"
            } else {
                ""
            };
            lines.push(format!(
                "{status} tests/test_generated.py::test_case{i}{suffix}"
            ));
        }
        lines.push(format!(
            "========================= {failure_count} failed in 1.00s ========================="
        ));
        lines
    }

    fn malformed_short_summary_diagnostic_log() -> Vec<String> {
        let mut lines = (0..50)
            .map(|i| format!("INFO setup output {i}"))
            .collect::<Vec<_>>();
        lines.push("=== diagnostic: short test summary info unavailable".into());
        lines.extend((0..10).map(|i| format!("FAILED outside.py::test_{i}")));
        lines.extend((10..20).map(|i| format!("ERROR outside.py::test_{i}")));
        lines
    }

    #[test]
    fn detects_pytest_format() {
        let c = cmp();
        let lines = [
            "============================= test session starts =============================",
            "collected 15 items",
            "tests/test_foo.py::test_basic PASSED [  6%]",
            "FAILED tests/test_foo.py::test_edge",
        ];
        assert_eq!(c.detect_format(&lines), LogFormat::Pytest);
    }

    #[test]
    fn detects_npm_format() {
        let c = cmp();
        let lines = ["npm WARN deprecated x", "npm ERR! something"];
        assert_eq!(c.detect_format(&lines), LogFormat::Npm);
    }

    #[test]
    fn detects_cargo_format() {
        let c = cmp();
        let lines = ["   Compiling app v0.1.0", "warning: unused variable"];
        assert_eq!(c.detect_format(&lines), LogFormat::Cargo);
    }

    #[test]
    fn detects_jest_format() {
        let c = cmp();
        let lines = ["PASS src/app.test.js", "Test Suites: 1 failed"];
        assert_eq!(c.detect_format(&lines), LogFormat::Jest);
    }

    #[test]
    fn detects_make_format() {
        let c = cmp();
        let lines = ["make[1]: Entering directory", "gcc -c main.c"];
        assert_eq!(c.detect_format(&lines), LogFormat::Make);
    }

    #[test]
    fn detects_generic_for_unrecognised_input() {
        let c = cmp();
        let lines = ["INFO Starting application", "DEBUG Initializing"];
        assert_eq!(c.detect_format(&lines), LogFormat::Generic);
    }

    #[test]
    fn level_classifier_word_boundary_matches() {
        let c = cmp();
        let lines = c.parse_lines(&["ERROR: critical", "warning: x", "INFO: x", "no level here"]);
        assert_eq!(lines[0].level, LogLevel::Error);
        assert_eq!(lines[1].level, LogLevel::Warn);
        assert_eq!(lines[2].level, LogLevel::Info);
        assert_eq!(lines[3].level, LogLevel::Unknown);
    }

    #[test]
    fn level_classifier_does_not_overfire_on_substrings() {
        let c = cmp();
        // Lines containing a level word as a substring of another word
        // SHOULD NOT match (word-boundary check).
        let lines = c.parse_lines(&["informant arrested", "errorless code", "warned-off"]);
        assert_eq!(lines[0].level, LogLevel::Unknown);
        assert_eq!(lines[1].level, LogLevel::Unknown);
        assert_eq!(lines[2].level, LogLevel::Unknown);
    }

    #[test]
    fn level_classifier_covers_every_level() {
        let c = cmp();
        let cases: &[(&str, LogLevel)] = &[
            ("ERROR: something went wrong", LogLevel::Error),
            ("error: file not found", LogLevel::Error),
            ("Error: Invalid input", LogLevel::Error),
            ("FATAL: system crash", LogLevel::Error),
            ("fatal error occurred", LogLevel::Error),
            ("CRITICAL: database down", LogLevel::Error),
            ("FAIL tests/test_foo.py", LogLevel::Fail),
            ("FAILED to connect", LogLevel::Fail),
            ("Test failed", LogLevel::Fail),
            ("WARN: deprecated function", LogLevel::Warn),
            ("WARNING: low disk space", LogLevel::Warn),
            ("warning: unused variable", LogLevel::Warn),
            ("INFO: starting process", LogLevel::Info),
            ("info starting", LogLevel::Info),
            ("DEBUG: variable x = 5", LogLevel::Debug),
            ("debug mode enabled", LogLevel::Debug),
            ("TRACE: entering function", LogLevel::Trace),
            ("Just some regular text", LogLevel::Unknown),
        ];
        for (line, expected) in cases {
            let parsed = c.parse_lines(&[line]);
            assert_eq!(parsed[0].level, *expected, "level for {line:?}");
        }
    }

    #[test]
    fn level_classifier_recognizes_ansi_prefixed_levels_without_false_positives() {
        let c = cmp();
        let positive: &[(&str, LogLevel)] = &[
            (
                "\x1b[2m2026-11-17T22:45:37.806331Z\x1b[0m \x1b[31mERROR\x1b[0m \x1b[2mtlog\x1b[0m\x1b[2m:\x1b[0m timeout",
                LogLevel::Error,
            ),
            ("\x1b[33m WARN\x1b[0m slow upstream", LogLevel::Warn),
            ("\x1b[32m INFO\x1b[0m ok", LogLevel::Info),
            ("\x1b[34mDEBUG\x1b[0m details", LogLevel::Debug),
            ("\x1b[35mTRACE\x1b[0m trace", LogLevel::Trace),
            ("\x1b[1;31mFATAL\x1b[0m crash", LogLevel::Error),
            ("\x1b[38;2;255;0;0mERROR\x1b[0m rgb", LogLevel::Error),
            ("\x1b[38:2:255:0:0mERROR\x1b[0m colon rgb", LogLevel::Error),
            ("\x1b[mERROR reset-prefixed", LogLevel::Error),
            ("\x1b[01;31m\x1b[KERROR\x1b[m\x1b[K grep color", LogLevel::Error),
            ("request\x1b[32mINFO\x1b[0m ERROR timeout", LogLevel::Error),
            ("\x1b[32mINFO\x1b[0mRMATION ERROR timeout", LogLevel::Error),
            (
                "\x1b[32mINFO\x1b[0m\x1b[KRMATION ERROR timeout",
                LogLevel::Error,
            ),
            (
                "WARN\x1b[01;31m\x1b[KING\x1b[m\x1b[K retrying",
                LogLevel::Warn,
            ),
            (
                "FAIL\x1b[01;31m\x1b[KED\x1b[m\x1b[K to start",
                LogLevel::Fail,
            ),
            ("ER\x1b[31mROR\x1b[0m mid-token", LogLevel::Error),
        ];
        for (line, expected) in positive {
            let parsed = c.parse_lines(&[line]);
            assert_eq!(parsed[0].level, *expected, "positive case {line:?}");
        }

        let negative = [
            "systemERROR occurred",
            "foo[31mERROR occurred",
            "[31mERROR occurred",
            "\x1b[31mERROR_CODE=1",
            "\x1b[31mmyERROR occurred",
            "request\x1b[32mINFO\x1b[0m waiting",
            "\x1b[32mINFO\x1b[0mRMATION waiting",
        ];
        for line in negative {
            let parsed = c.parse_lines(&[line]);
            assert_eq!(parsed[0].level, LogLevel::Unknown, "negative case {line:?}");
        }
    }

    #[test]
    fn level_classifier_ansi_with_negation_confidence_and_cr() {
        let c = cmp();
        assert_eq!(
            c.levels.classify_with_confidence("\x1b[31m0 errors\x1b[0m"),
            (LogLevel::Unknown, false)
        );
        assert_eq!(
            c.levels.classify_with_confidence("no \x1b[31merror\x1b[0m"),
            (LogLevel::Unknown, false)
        );
        assert_eq!(
            c.levels.classify_with_confidence(
                "Retries remaining: 0\x1b[0m\r\x1b[31mERROR\x1b[0m: connection refused"
            ),
            (LogLevel::Error, false)
        );
        assert_eq!(
            c.levels
                .classify_with_confidence("worker 0 \x1b[31mERROR\x1b[0m: disk full"),
            (LogLevel::Error, false)
        );
        assert_eq!(
            c.levels
                .classify_with_confidence("[\x1b[33mwarn\x1b[0m] slow query"),
            (LogLevel::Warn, false)
        );
    }

    #[test]
    fn compress_ansi_tracing_log_keeps_errors_and_preserves_ccr_original() {
        let mut raw_lines = Vec::with_capacity(200);
        for i in 0..200 {
            let ts = format!("\x1b[2m2026-11-17T22:44:{:02}.000000Z\x1b[0m", i % 60);
            if i % 50 == 49 {
                raw_lines.push(format!(
                    "{ts} \x1b[31mERROR\x1b[0m \x1b[2mtlog\x1b[0m\x1b[2m:\x1b[0m timeout req_id={i}"
                ));
            } else if i % 50 == 17 {
                raw_lines.push(format!(
                    "{ts} \x1b[33m WARN\x1b[0m \x1b[2mtlog\x1b[0m\x1b[2m:\x1b[0m slow req_id={i}"
                ));
            } else {
                raw_lines.push(format!(
                    "{ts} \x1b[32m INFO\x1b[0m \x1b[2mtlog\x1b[0m\x1b[2m:\x1b[0m ok req_id={i}"
                ));
            }
        }
        let content = raw_lines.join("\n");
        let store = InMemoryCcrStore::new();
        let (res, _) = cmp().compress_with_store(&content, 1.0, Some(&store));

        assert_eq!(res.stats.get("errors").copied(), Some(4));
        assert_eq!(
            res.compressed
                .lines()
                .filter(|l| l.contains("ERROR") && !l.starts_with('['))
                .count(),
            4
        );
        let key = res.cache_key.expect("CCR key should be emitted");
        assert_eq!(store.get(&key).as_deref(), Some(content.as_str()));
    }

    #[test]
    fn compress_counts_error_after_ansi_styled_info_suffix() {
        let mut raw_lines = Vec::with_capacity(200);
        for i in 0..200 {
            if i == 50 {
                raw_lines.push("request\x1b[32mINFO\x1b[0m ERROR timeout".to_string());
            } else if i == 150 {
                raw_lines.push("ERROR control".to_string());
            } else {
                raw_lines.push(format!("INFO waiting req_id={i}"));
            }
        }
        let content = raw_lines.join("\n");
        let mut cfg = LogCompressorConfig::default();
        cfg.enable_ccr = false;
        cfg.error_context_lines = 0;
        let (res, _stats) = LogCompressor::new(cfg).compress(&content, 1.0);

        assert_eq!(res.stats.get("errors").copied(), Some(2));
        assert!(
            res.compressed.contains("ERROR timeout"),
            "timeout row retained"
        );
        assert!(
            res.compressed.contains("ERROR control"),
            "control row retained"
        );
    }

    #[test]
    fn compress_counts_error_after_ansi_styled_info_prefix() {
        let mut raw_lines = Vec::with_capacity(200);
        for i in 0..200 {
            if i == 50 {
                raw_lines.push("\x1b[32mINFO\x1b[0mRMATION ERROR timeout".to_string());
            } else if i == 150 {
                raw_lines.push("ERROR control".to_string());
            } else {
                raw_lines.push(format!("INFO waiting req_id={i}"));
            }
        }
        let content = raw_lines.join("\n");
        let mut cfg = LogCompressorConfig::default();
        cfg.enable_ccr = false;
        cfg.error_context_lines = 0;
        let (res, _stats) = LogCompressor::new(cfg).compress(&content, 1.0);

        assert_eq!(res.stats.get("errors").copied(), Some(2));
        assert!(
            res.compressed.contains("ERROR timeout"),
            "timeout row retained"
        );
        assert!(
            res.compressed.contains("ERROR control"),
            "control row retained"
        );
    }

    #[test]
    fn compress_retains_split_ansi_warning_and_failure_levels() {
        let warn_line = "WARN\x1b[01;31m\x1b[KING\x1b[m\x1b[K retrying";
        let fail_line = "FAIL\x1b[01;31m\x1b[KED\x1b[m\x1b[K to start";
        let error_line = "ERROR control";
        let mut raw_lines = Vec::with_capacity(200);
        for i in 0..200 {
            if i == 40 {
                raw_lines.push(warn_line.to_string());
            } else if i == 80 {
                raw_lines.push(fail_line.to_string());
            } else if i == 150 {
                raw_lines.push(error_line.to_string());
            } else {
                raw_lines.push(format!("INFO waiting req_id={i}"));
            }
        }
        let content = raw_lines.join("\n");
        let mut cfg = LogCompressorConfig::default();
        cfg.enable_ccr = false;
        cfg.error_context_lines = 0;
        let (res, _stats) = LogCompressor::new(cfg).compress(&content, 1.0);

        assert_eq!(res.stats.get("warnings").copied(), Some(1));
        assert_eq!(res.stats.get("fails").copied(), Some(1));
        assert_eq!(res.stats.get("errors").copied(), Some(1));
        assert!(res.compressed.contains(warn_line), "split warning retained");
        assert!(res.compressed.contains(fail_line), "split failure retained");
        assert!(res.compressed.contains(error_line), "control row retained");

        let store = InMemoryCcrStore::new();
        let (ccr_res, _) = cmp().compress_with_store(&content, 1.0, Some(&store));
        let key = ccr_res.cache_key.expect("CCR key should be emitted");
        assert_eq!(store.get(&key).as_deref(), Some(content.as_str()));
    }

    #[test]
    fn score_line_orders_levels_and_boosts() {
        let line = |level: LogLevel, is_stack_trace: bool, is_summary: bool| LogLine {
            line_number: 0,
            content: String::new(),
            level,
            is_stack_trace,
            is_summary,
            low_confidence_error: false,
            score: 0.0,
        };
        let info = score_log_line(&line(LogLevel::Info, false, false));
        assert!(score_log_line(&line(LogLevel::Error, false, false)) > info);
        assert!(score_log_line(&line(LogLevel::Fail, false, false)) > info);
        assert_eq!(score_log_line(&line(LogLevel::Warn, false, false)), 0.5);
        let plain = score_log_line(&line(LogLevel::Unknown, false, false));
        assert!(score_log_line(&line(LogLevel::Unknown, true, false)) > plain);
        assert!(score_log_line(&line(LogLevel::Unknown, false, true)) > plain);
    }

    #[test]
    fn recognizes_pytest_short_summary_entries_by_section_and_line_number() {
        let lines = [
            "FAILED outside.py::test_lookalike",
            "================ short test summary info ================",
            "FAILED tests/test_a.py::test_short",
            "ERROR tests/test_b.py::test_long - RuntimeError: boom",
            "not a summary entry",
            "================ 2 failed in 0.1s ================",
            "FAILED outside.py::test_after",
            "=== short test summary info ===",
            "FAILED tests/test_c.py::test_eof - assertion failed",
        ];

        let entries = pytest_short_summary_entries(&lines);
        assert_eq!(
            entries,
            BTreeMap::from([
                (2, "tests/test_a.py::test_short".to_string()),
                (3, "tests/test_b.py::test_long".to_string()),
                (8, "tests/test_c.py::test_eof".to_string()),
            ])
        );

        let parsed = cmp().parse_lines(&lines);
        assert!(!parsed[0].is_summary);
        assert!(parsed[2].is_summary);
        assert!(parsed[3].is_summary);
        assert!(!parsed[6].is_summary);
        assert!(parsed[8].is_summary);
    }

    #[test]
    fn recognizes_complete_crlf_short_summary_separators_and_preserves_content() {
        let lines = [
            "=== diagnostic: short test summary info unavailable\r",
            "FAILED outside.py::test_before\r",
            "=== short test summary info ===\r",
            "FAILED tests/test_a.py::test_short\r",
            "ERROR tests/test_b.py::test_long - RuntimeError: boom\r",
            "=== 2 failed in 0.1s ===\r",
            "FAILED outside.py::test_after\r",
            "=== short test summary info ===\r",
            "FAILED tests/test_c.py::test_eof - AssertionError\r",
        ];

        let entries = pytest_short_summary_entries(&lines);
        assert_eq!(
            entries,
            BTreeMap::from([
                (3, "tests/test_a.py::test_short".to_string()),
                (4, "tests/test_b.py::test_long".to_string()),
                (8, "tests/test_c.py::test_eof".to_string()),
            ])
        );

        let parsed = cmp().parse_lines(&lines);
        assert!(!parsed[1].is_summary);
        assert!(parsed[3].is_summary);
        assert!(parsed[4].is_summary);
        assert!(!parsed[6].is_summary);
        assert!(parsed[8].is_summary);
        assert_eq!(parsed[3].content, lines[3]);
    }

    #[test]
    fn keeps_all_crlf_short_summary_entries_with_non_binding_cap() {
        let contents = pytest_failure_log(20, true)
            .into_iter()
            .map(|line| format!("{line}\r"))
            .collect::<Vec<_>>();
        let lines = contents.iter().map(String::as_str).collect::<Vec<_>>();
        let c = LogCompressor::new(LogCompressorConfig {
            max_errors: 2,
            error_context_lines: 0,
            max_total_lines: 1_000,
            min_lines_for_ccr: 50,
            enable_ccr: false,
            ..Default::default()
        });

        let parsed = c.parse_lines(&lines);
        let mut selection_stats = LogCompressorStats::default();
        let selected = c.select_lines(&parsed, 1_000.0, &mut selection_stats);
        assert_eq!(selection_stats.lines_dropped_by_global_cap, 0);
        for i in 0..20 {
            let expected_id = format!("tests/test_generated.py::test_case{i}");
            assert!(selected
                .iter()
                .any(|line| line.content.contains(&expected_id)));
        }

        let (result, compression_stats) = c.compress(&contents.join("\n"), 1_000.0);
        assert_eq!(compression_stats.lines_dropped_by_global_cap, 0);
        assert!(result.compressed_line_count < result.original_line_count);
        for i in 0..20 {
            let expected = format!("tests/test_generated.py::test_case{i}");
            assert!(result
                .compressed
                .lines()
                .any(|line| line.contains(&expected)));
        }
    }

    #[test]
    fn malformed_short_summary_diagnostic_does_not_recognize_protect_or_name_entries() {
        let contents = malformed_short_summary_diagnostic_log();
        let lines = contents.iter().map(String::as_str).collect::<Vec<_>>();
        assert_eq!(lines.len(), 71);
        assert!(pytest_short_summary_entries(&lines).is_empty());

        for keep_summary_lines in [false, true] {
            let c = LogCompressor::new(LogCompressorConfig {
                max_errors: 2,
                error_context_lines: 0,
                keep_summary_lines,
                max_total_lines: 1_000,
                enable_ccr: false,
                ..Default::default()
            });
            let parsed = c.parse_lines(&lines);
            assert!(parsed[51..].iter().all(|line| !line.is_summary));

            let mut selection_stats = LogCompressorStats::default();
            let selected = c.select_lines(&parsed, 1_000.0, &mut selection_stats);
            assert_eq!(selection_stats.lines_dropped_by_global_cap, 0);
            let selected_lookalikes = selected
                .iter()
                .filter(|line| matches!(line.level, LogLevel::Error | LogLevel::Fail))
                .map(|line| line.line_number)
                .collect::<Vec<_>>();
            assert_eq!(selected_lookalikes, vec![51, 60, 61, 70]);

            let (output, _) = c.format_output(&selected, &parsed);
            assert!(!output.contains("; omitted: "));
        }
    }

    #[test]
    fn keeps_all_short_summary_entries_with_non_binding_cap() {
        for (failure_count, mixed) in [(15, false), (16, false), (20, true), (200, false)] {
            let lines = pytest_failure_log(failure_count, mixed);
            let refs = lines.iter().map(String::as_str).collect::<Vec<_>>();
            let c = LogCompressor::new(LogCompressorConfig {
                max_errors: 10,
                error_context_lines: 0,
                max_total_lines: 1_000,
                min_lines_for_ccr: 50,
                enable_ccr: false,
                ..Default::default()
            });

            let parsed = c.parse_lines(&refs);
            let mut selection_stats = LogCompressorStats::default();
            let selected = c.select_lines(&parsed, 1_000.0, &mut selection_stats);
            assert_eq!(selection_stats.lines_dropped_by_global_cap, 0);
            let selected_contents = selected
                .iter()
                .map(|line| line.content.as_str())
                .collect::<BTreeSet<_>>();
            for i in 0..failure_count {
                let expected_id = format!("tests/test_generated.py::test_case{i}");
                assert!(
                    selected_contents.iter().any(|line| {
                        line.strip_prefix("FAILED ")
                            .or_else(|| line.strip_prefix("ERROR "))
                            .map(|rest| rest.split_once(" - ").map_or(rest, |(id, _)| id))
                            == Some(expected_id.as_str())
                    }),
                    "test_case{i} was not retained for {failure_count} failures"
                );
            }

            let content = lines.join("\n");
            let (result, compression_stats) = c.compress(&content, 1_000.0);
            assert_eq!(compression_stats.lines_dropped_by_global_cap, 0);
            assert!(result.compressed_line_count < result.original_line_count);
            for i in 0..failure_count {
                let expected_id = format!("tests/test_generated.py::test_case{i}");
                assert!(
                    result.compressed.lines().any(|line| {
                        line.strip_prefix("FAILED ")
                            .or_else(|| line.strip_prefix("ERROR "))
                            .map(|rest| rest.split_once(" - ").map_or(rest, |(id, _)| id))
                            == Some(expected_id.as_str())
                    }),
                    "test_case{i} was not in compressed output for {failure_count} failures"
                );
            }
        }
    }

    /// The issue #3814 reproduction shape, with a distinct `E ` message per
    /// failure so tests can tell which failure's detail survived.
    fn pytest_issue_log(failure_count: usize) -> String {
        let mut lines = vec![
            "============================= test session starts ============================="
                .to_string(),
            "collected 400 items".to_string(),
            String::new(),
        ];
        lines.extend(
            (0..40).map(|i| {
                format!("tests/test_module_{i:02}.py ..........................  [ {i:2}%]")
            }),
        );
        lines.push(
            "=================================== FAILURES =================================="
                .into(),
        );
        for i in 1..=failure_count {
            lines.extend([
                format!("____________________ test_case{i:03} ____________________"),
                String::new(),
                ">       assert result == expected".to_string(),
                format!("E       AssertionError: mismatch in test_case{i:03}"),
                String::new(),
                "tests/t.py:42: AssertionError".to_string(),
            ]);
        }
        lines.push(
            "=========================== short test summary info ==========================="
                .into(),
        );
        lines.extend(
            (1..=failure_count)
                .map(|i| format!("FAILED tests/t.py::test_case{i:03} - AssertionError: mismatch")),
        );
        lines.push(format!(
            "=============== {failure_count} failed, 380 passed in 41.02s =============="
        ));
        lines.join("\n")
    }

    #[test]
    fn binding_cap_reserves_pytest_totals_and_first_error_line() {
        for failure_count in [60, 200] {
            let (result, stats) = cmp().compress(&pytest_issue_log(failure_count), 1.0);
            assert!(stats.lines_dropped_by_global_cap > 0, "{failure_count}");
            let out = &result.compressed;
            assert!(
                out.contains(&format!("{failure_count} failed, 380 passed")),
                "totals line dropped at {failure_count}: {out}"
            );
            assert!(
                out.contains("E       AssertionError: mismatch in test_case001"),
                "first failure's E line dropped at {failure_count}: {out}"
            );

            // Every entry is still kept or named: kept + listed + K == total.
            let kept = out
                .lines()
                .filter(|l| l.starts_with("FAILED tests/t.py::"))
                .count();
            let marker = out.lines().last().unwrap();
            let named = marker
                .split("; omitted: ")
                .nth(1)
                .expect("omitted entries must be named")
                .trim_end_matches(']');
            let listed = named.split(", ").filter(|p| !p.starts_with('+')).count();
            let overflow = named
                .rsplit(", +")
                .next()
                .and_then(|tail| tail.strip_suffix(" more"))
                .map_or(0, |k| k.parse::<usize>().unwrap());
            assert_eq!(kept + listed + overflow, failure_count, "{marker}");
        }
    }

    #[test]
    fn global_cap_precedence_is_flag_dependent_and_deterministic() {
        let mut contents = (0..10)
            .map(|i| format!("FAILED traceback.py::test_early_{i}\r"))
            .collect::<Vec<_>>();
        contents.push("================ short test summary info ================\r".into());
        contents
            .extend((0..10).map(|i| format!("FAILED tests/test_summary.py::test_summary_{i}\r")));
        contents.push("================ 10 failed in 0.1s ================\r".into());
        let lines = contents.iter().map(String::as_str).collect::<Vec<_>>();

        // keep_summary_lines=true: the totals line (21) is reserved, and the
        // short-summary entries win the remaining equal-score ties.
        for (keep_summary_lines, expected) in [
            (true, (11..20).chain([21]).collect::<Vec<_>>()),
            (false, (0..10).collect::<Vec<_>>()),
        ] {
            let c = LogCompressor::new(LogCompressorConfig {
                max_errors: 20,
                error_context_lines: 0,
                keep_summary_lines,
                max_total_lines: 10,
                ..Default::default()
            });
            let parsed = c.parse_lines(&lines);
            let mut stats = LogCompressorStats::default();
            let selected = c.select_lines(&parsed, 1.0, &mut stats);
            assert!(
                stats.lines_dropped_by_global_cap > 0,
                "keep_summary_lines={keep_summary_lines}"
            );
            assert_eq!(
                selected
                    .iter()
                    .map(|line| line.line_number)
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[test]
    fn fixed_in_3e5_chained_exception_traces_survive_blank_lines() {
        // Python machine terminated stack trace on first blank line,
        // dropping subsequent frames in chained-exception traces. The
        // Rust dispatcher continues across blank lines for Python tracebacks.
        let c = cmp();
        let lines = c.parse_lines(&[
            "Traceback (most recent call last):",
            "  File \"a.py\", line 1, in <module>",
            "ValueError: x",
            "",
            "During handling of the above exception, another exception occurred:",
            "",
            "Traceback (most recent call last):",
            "  File \"b.py\", line 2, in <module>",
            "RuntimeError: y",
        ]);
        // First trace: lines 0-2 (header, frame, terminator)
        // Blank lines (3, 5): kept inside trace, NOT terminating
        // The "During handling..." line is a Traceback continuation marker
        // Second trace re-opens at line 6 with a fresh "Traceback ..." header
        for (i, expect) in [
            (0, true),
            (1, true),
            (2, true),
            (3, true),
            (4, true),
            (5, true),
            (6, true),
            (7, true),
            (8, true),
        ] {
            assert_eq!(
                lines[i].is_stack_trace, expect,
                "line {}: '{}' expected is_stack_trace={}",
                i, lines[i].content, expect
            );
        }
    }

    #[test]
    fn fixed_in_3e5_dedupe_preserves_distinct_messages() {
        // Python normalised digits/paths/hex globally, which collapsed
        // these two distinct errors at different addresses into one.
        let c = cmp();
        let warnings = vec![
            LogLine::new(0, "segfault at 0xdeadbeef in thread main"),
            LogLine::new(1, "heap overflow at 0xcafef00d in thread worker"),
        ];
        let deduped = c.dedupe_similar(warnings);
        // Different message prefixes = distinct entries.
        assert_eq!(deduped.len(), 2);
    }

    #[test]
    fn dedupe_collapses_genuinely_repeated_warnings() {
        let c = cmp();
        let warnings = vec![
            LogLine::new(0, "warning: file /tmp/a/123 issue"),
            LogLine::new(1, "warning: file /tmp/b/999 issue"),
        ];
        let deduped = c.dedupe_similar(warnings);
        assert_eq!(deduped.len(), 1);
    }

    #[test]
    fn select_lines_caps_global_total() {
        let c = LogCompressor::new(LogCompressorConfig {
            max_total_lines: 12,
            stack_trace_max_lines: 2,
            min_lines_for_ccr: 1, // exercise full pipeline on small inputs
            ..Default::default()
        });
        // 60 INFO lines (low score) + a couple of errors (high score).
        let mut content = String::new();
        for i in 0..60 {
            content.push_str(&format!("INFO line {}\n", i));
        }
        content.push_str("ERROR something exploded\n");
        content.push_str("ERROR another failure\n");
        let (result, stats) = c.compress(&content, 1.0);
        assert!(result.compressed_line_count <= 12);
        assert_eq!(stats.format, Some(LogFormat::Generic));
        assert!(stats.lines_dropped_by_global_cap > 0 || result.compressed_line_count <= 12);
    }

    #[test]
    fn empty_input_returns_unchanged() {
        let c = cmp();
        let (result, _) = c.compress("a\nb\nc", 1.0);
        // Below min_lines_for_ccr (50) → verbatim.
        assert_eq!(result.compressed, "a\nb\nc");
        assert_eq!(result.compression_ratio, 1.0);
    }

    #[test]
    fn ccr_marker_emitted_when_thresholds_clear() {
        let c = LogCompressor::new(LogCompressorConfig {
            max_total_lines: 5,
            min_lines_for_ccr: 5,
            min_compression_ratio_for_ccr: 0.95, // permissive for the test
            ..Default::default()
        });
        let mut content = String::new();
        for i in 0..50 {
            content.push_str(&format!("INFO line {}\n", i));
        }
        content.push_str("ERROR boom\n");
        let store = InMemoryCcrStore::new();
        let (result, stats) = c.compress_with_store(&content, 1.0, Some(&store));
        assert!(result.cache_key.is_some(), "cache_key should be populated");
        assert!(stats.ccr_emitted);
        let key = result.cache_key.as_ref().unwrap();
        assert_eq!(store.get(key).unwrap(), content);
    }

    #[test]
    fn ccr_marker_includes_error_types_and_files_when_available() {
        let c = LogCompressor::new(LogCompressorConfig {
            max_total_lines: 15,
            max_errors: 2,
            min_lines_for_ccr: 5,
            min_compression_ratio_for_ccr: 0.95,
            ..Default::default()
        });
        let mut content = String::new();
        for i in 0..10 {
            content.push_str(&format!("INFO line {}\n", i));
        }
        // 15 distinct error codes across 15 distinct files -- well beyond
        // max_total_lines=15 and max_errors=2, so most must be dropped and
        // should surface in the marker's descriptor.
        let codes = [
            "E0425", "E0308", "E0599", "E0382", "E0502", "E0106", "E0433", "E0603", "E0507",
            "E0716", "E0499", "E0658", "E0308", "E0596", "E0277",
        ];
        for (i, code) in codes.iter().enumerate() {
            content.push_str(&format!(
                "error[{code}]: real distinct compile error #{i}\n"
            ));
            content.push_str(&format!(" --> src/module_{i}.rs:{}:1\n", i + 1));
        }

        let store = InMemoryCcrStore::new();
        let (result, stats) = c.compress_with_store(&content, 1.0, Some(&store));
        assert!(stats.ccr_emitted, "expected a CCR marker to be emitted");
        let compressed = &result.compressed;
        assert!(
            compressed.contains("exception type"),
            "marker should describe dropped exception types: {compressed}"
        );
        assert!(
            compressed.contains("file"),
            "marker should describe dropped files: {compressed}"
        );
        // The retrieval contract must survive unchanged: downstream marker
        // detection (Python `CCR_RETRIEVAL_MARKER_RE`, `tool_injection.py`)
        // keys off this exact substring.
        assert!(compressed.contains("Retrieve more: hash="));
    }

    #[test]
    fn summarize_omitted_excludes_error_type_and_file_visible_in_kept_lines() {
        // KeyError/foo.py appear in both a kept line and a dropped line;
        // ValueError/bar.py appear only in a dropped line. The descriptor
        // must describe only what retrieval would actually add, so the
        // dropped-but-also-visible pair should not be repeated. File names
        // themselves are never printed (the marker only counts distinct
        // files), so this is checked via the file count, not file text.
        let all_lines = vec![
            LogLine::new(0, "KeyError: 'port'"),
            LogLine::new(1, "File \"foo.py\", line 3"),
            LogLine::new(2, "KeyError: 'port'"),
            LogLine::new(3, "File \"foo.py\", line 9"),
            LogLine::new(4, "ValueError: bad literal"),
            LogLine::new(5, "File \"bar.py\", line 1"),
        ];
        // Lines 0 and 1 survive compression; 2-5 are dropped.
        let selected = vec![all_lines[0].clone(), all_lines[1].clone()];

        let descriptor = summarize_omitted(&all_lines, &selected);

        assert!(
            !descriptor.contains("KeyError"),
            "KeyError is already visible in a kept line, should not repeat: {descriptor}"
        );
        assert!(
            descriptor.contains("ValueError"),
            "ValueError only appears in dropped lines, should be described: {descriptor}"
        );
        // Only bar.py should count: foo.py is excluded because it's also
        // extractable from a kept line (line 1), so the dropped-file count
        // must be 1, not 2.
        assert_eq!(descriptor, ": 1 file, 1 exception type (ValueError)");
    }

    #[test]
    fn ccr_marker_descriptor_empty_when_nothing_extractable() {
        // Plain INFO/ERROR content with no exception-type or file-path
        // shaped lines: the descriptor must stay empty rather than
        // fabricate a label, and the pre-existing marker shape must be
        // unchanged for content this feature has nothing to say about.
        let c = LogCompressor::new(LogCompressorConfig {
            max_total_lines: 5,
            min_lines_for_ccr: 5,
            min_compression_ratio_for_ccr: 0.95,
            ..Default::default()
        });
        let mut content = String::new();
        for i in 0..50 {
            content.push_str(&format!("INFO line {}\n", i));
        }
        content.push_str("ERROR boom\n");
        let store = InMemoryCcrStore::new();
        let (result, _stats) = c.compress_with_store(&content, 1.0, Some(&store));
        assert!(result.compressed.contains("lines compressed to"));
        assert!(!result.compressed.contains("exception type"));
        assert!(!result.compressed.contains(" file"));
    }

    #[test]
    fn omitted_marker_counts_only_dropped_lines_on_live_path() {
        let mut lines = (0..400)
            .map(|i| format!("INFO worker processed item {i}"))
            .collect::<Vec<_>>();
        let error = "ERROR worker failed: connection reset";
        lines.insert(200, error.to_string());
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..Default::default()
        });
        let (result, _) = c.compress(&lines.join("\n"), 1.0);
        let marker = result
            .compressed
            .lines()
            .find(|line| line.contains("lines omitted:"))
            .expect("large input must have omitted lines");
        let pattern = Regex::new(r"(\d+) (ERROR|FAIL|WARN|INFO)").unwrap();
        let mut level_counts = pattern.captures_iter(marker);
        let count = level_counts.next().expect("omitted INFO count");

        assert!(result.compressed.lines().any(|line| line == error));
        assert_eq!(&count[2], "INFO");
        assert_eq!(
            count[1].parse::<usize>().unwrap(),
            result.original_line_count - result.compressed_line_count
        );
        assert!(level_counts.next().is_none());
        assert_eq!(
            marker,
            format!("[{} lines omitted: {} INFO]", &count[1], &count[1])
        );
        assert_eq!(result.stats["errors"], 1);
        assert_eq!(result.stats["info"], 400);
    }

    #[test]
    fn omitted_non_severity_lines_keep_count_notice_on_live_path() {
        use std::fmt::Write as _;

        let count_pattern = Regex::new(r"(?m)^\[(\d+) lines omitted[^\]]*\]$").unwrap();
        let level_pattern = Regex::new(r"\d+ (ERROR|FAIL|WARN|INFO)\b").unwrap();
        let error = "ERROR retained failure";
        for prefix in ["DEBUG ", "TRACE ", ""] {
            let mut input = String::with_capacity(4096);
            for i in 0..100 {
                writeln!(input, "{prefix}progress step {i}").unwrap();
            }
            input.push_str(error);
            let c = LogCompressor::new(LogCompressorConfig {
                enable_ccr: false,
                ..Default::default()
            });
            let (result, _) = c.compress(&input, 1.0);
            let marker = count_pattern
                .captures(&result.compressed)
                .expect("dropped lines must retain an omission count");
            assert_eq!(
                marker[1].parse::<usize>().unwrap(),
                result.original_line_count - result.compressed_line_count
            );
            assert!(!level_pattern.is_match(marker.get(0).unwrap().as_str()));
            assert_eq!(
                marker.get(0).unwrap().as_str(),
                format!("[{} lines omitted]", &marker[1])
            );
            assert!(result.compressed.lines().any(|line| line == error));
            assert_eq!(result.stats["errors"], 1);
            assert_eq!(result.stats["total"], 101);
        }
    }

    #[test]
    fn format_output_preserves_input_totals() {
        let c = cmp();
        let all_lines = vec![
            LogLine::new(0, "ERROR a"),
            LogLine::new(1, "WARN b"),
            LogLine::new(2, "INFO c"),
            LogLine::new(3, "INFO d"),
        ]
        .into_iter()
        .map(|mut l| {
            l.level = if l.content.contains("ERROR") {
                LogLevel::Error
            } else if l.content.contains("WARN") {
                LogLevel::Warn
            } else {
                LogLevel::Info
            };
            l
        })
        .collect::<Vec<_>>();
        let selected = vec![all_lines[0].clone()];
        let (output, stats) = c.format_output(&selected, &all_lines);
        assert_eq!(stats["errors"], 1);
        assert_eq!(stats["info"], 2);
        assert_eq!(output, "ERROR a\n[3 lines omitted: 1 WARN, 2 INFO]");
    }

    #[test]
    fn format_output_names_all_omitted_short_summary_entries_with_bounded_suffix() {
        for count in [3, 5, 7] {
            let mut contents = vec!["=== short test summary info ===\r".to_string()];
            for i in 0..count {
                contents.push(format!("FAILED tests/test_ids.py::test_{i}\r"));
            }
            contents.push("=== failures complete ===\r".to_string());
            let refs = contents.iter().map(String::as_str).collect::<Vec<_>>();
            let all_lines = cmp().parse_lines(&refs);
            let selected = vec![all_lines[0].clone(), all_lines[count + 1].clone()];

            let (output, _) = cmp().format_output(&selected, &all_lines);
            let shown = (0..count.min(5))
                .map(|i| format!("tests/test_ids.py::test_{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            let overflow = if count > 5 {
                format!(", +{} more", count - 5)
            } else {
                String::new()
            };
            assert_eq!(
                output.lines().last().unwrap(),
                format!("[{count} lines omitted: {count} FAIL; omitted: {shown}{overflow}]")
            );
        }
    }

    #[test]
    fn format_output_omission_naming_tracks_identity_order_and_repeated_ids() {
        let contents = [
            "=== short test summary info ===",
            "ERROR tests/test_ids.py::test_error - RuntimeError: boom",
            "FAILED tests/test_ids.py::test_repeat",
            "FAILED tests/test_ids.py::test_repeat - first failure",
            "FAILED tests/test_ids.py::test_kept",
            "=== failures complete ===",
        ];
        let all_lines = cmp().parse_lines(&contents);
        let selected = vec![
            all_lines[0].clone(),
            all_lines[4].clone(),
            all_lines[5].clone(),
        ];

        let (output, stats) = cmp().format_output(&selected, &all_lines);
        assert_eq!(
            output.lines().last().unwrap(),
            "[3 lines omitted: 1 ERROR, 2 FAIL; omitted: tests/test_ids.py::test_error, tests/test_ids.py::test_repeat, tests/test_ids.py::test_repeat]"
        );
        assert_eq!(stats["errors"], 1);
        assert_eq!(stats["fails"], 3);
    }

    #[test]
    fn keep_summary_lines_false_names_entries_omitted_by_category_selection() {
        let contents = [
            "=== short test summary info ===",
            "FAILED tests/test_ids.py::test_0",
            "FAILED tests/test_ids.py::test_1",
            "FAILED tests/test_ids.py::test_2",
            "FAILED tests/test_ids.py::test_3",
            "=== failures complete ===",
        ];
        let c = LogCompressor::new(LogCompressorConfig {
            max_errors: 2,
            error_context_lines: 0,
            keep_summary_lines: false,
            max_total_lines: 100,
            ..Default::default()
        });
        let all_lines = c.parse_lines(&contents);
        let mut selection_stats = LogCompressorStats::default();
        let selected = c.select_lines(&all_lines, 100.0, &mut selection_stats);
        assert_eq!(selection_stats.lines_dropped_by_global_cap, 0);
        assert_eq!(
            selected
                .iter()
                .map(|line| line.line_number)
                .collect::<Vec<_>>(),
            vec![1, 4]
        );

        let (output, _) = c.format_output(&selected, &all_lines);
        assert_eq!(
            output.lines().last().unwrap(),
            "[4 lines omitted: 2 FAIL, 1 INFO; omitted: tests/test_ids.py::test_1, tests/test_ids.py::test_2]"
        );
    }

    #[test]
    fn score_line_caps_at_one_point_zero() {
        let line = LogLine {
            line_number: 0,
            content: "ERROR summary".into(),
            level: LogLevel::Error,
            is_stack_trace: true,
            is_summary: true,
            low_confidence_error: false,
            score: 0.0,
        };
        // Documented cap (Bug #4 in the audit); preserves Python behavior.
        assert_eq!(score_log_line(&line), 1.0);
    }

    #[test]
    fn select_with_first_last_keeps_both_endpoints() {
        let c = cmp();
        let lines: Vec<LogLine> = (0..5)
            .map(|i| {
                let mut l = LogLine::new(i, format!("line {}", i));
                l.score = if i == 2 { 0.9 } else { 0.1 };
                l
            })
            .collect();
        let kept = c.select_with_first_last(&lines, 3);
        let line_nums: Vec<_> = kept.iter().map(|l| l.line_number).collect();
        assert!(line_nums.contains(&0));
        assert!(line_nums.contains(&4));
        // Third slot goes to the high-scoring middle line.
        assert!(line_nums.contains(&2));
    }

    // ─── Language-aware stack-trace flavors ────────────────────────────

    fn trace_flags(c: &LogCompressor, lines: &[&str]) -> Vec<bool> {
        c.parse_lines(lines)
            .iter()
            .map(|l| l.is_stack_trace)
            .collect()
    }

    #[test]
    fn go_panic_and_goroutine_dump_detected() {
        let c = cmp();
        let lines = [
            "some build output",
            "panic: runtime error: index out of range [3] with length 3",
            "",
            "goroutine 1 [running]:",
            "main.lookup(0x1, 0x2)",
            "\t/app/pkg/lookup.go:42 +0x1d",
            "main.main()",
            "\t/app/main.go:10 +0x20",
            "exit status 2",
        ];
        let flags = trace_flags(&c, &lines);
        assert!(!flags[0]);
        // panic opener through both frame pairs are all one trace.
        assert!(flags[1..8].iter().all(|&f| f), "flags: {:?}", flags);
        assert!(!flags[8]);
    }

    #[test]
    fn rust_panic_backtrace_detected_with_message_line() {
        let c = cmp();
        let lines = [
            "thread 'main' panicked at src/main.rs:5:5:",
            "index out of bounds: the len is 3 but the index is 99",
            "stack backtrace:",
            "   0: rust_begin_unwind",
            "             at /rustc/abc123/library/std/src/panicking.rs:645:5",
            "   1: core::panicking::panic_fmt",
            "   2: app::run",
            "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace",
            "done",
        ];
        let flags = trace_flags(&c, &lines);
        // The free-text message line after the opener stays in the trace.
        assert!(flags[..8].iter().all(|&f| f), "flags: {:?}", flags);
        assert!(!flags[8]);
    }

    #[test]
    fn dotnet_trace_continues_across_inner_exception() {
        let c = cmp();
        let lines = [
            "Unhandled exception. System.InvalidOperationException: outer failed",
            " ---> System.ArgumentNullException: inner value was null",
            "   at App.Data.Load(String path) in /src/App/Data.cs:line 42",
            "   --- End of inner exception stack trace ---",
            "   at App.Program.Main(String[] args) in /src/App/Program.cs:line 12",
            "Build finished.",
        ];
        let flags = trace_flags(&c, &lines);
        assert!(flags[..5].iter().all(|&f| f), "flags: {:?}", flags);
        assert!(!flags[5]);
    }

    #[test]
    fn java_chain_continues_across_caused_by() {
        let c = cmp();
        let lines = [
            "at com.example.Service.call(Service.java:10)",
            "at com.example.Main.run(Main.java:5)",
            "Caused by: java.io.IOException: disk gone",
            "at com.example.Disk.read(Disk.java:77)",
            "... 17 more",
            "INFO next request",
        ];
        let parsed = c.parse_lines(&lines);
        let flags: Vec<bool> = parsed.iter().map(|l| l.is_stack_trace).collect();
        assert!(flags[..5].iter().all(|&f| f), "flags: {:?}", flags);
        assert!(!flags[5]);
        // And selection groups it as ONE trace, not three.
        let mut stats = LogCompressorStats::default();
        let _ = c.select_lines(&parsed, 1.0, &mut stats);
        assert_eq!(stats.stack_traces_seen, 1);
    }

    // ─── Frame collapse ─────────────────────────────────────────────────

    fn java_chained_trace(runtime_frames: usize) -> String {
        let mut lines =
            vec!["Exception in thread \"main\" java.lang.IllegalStateException: boom".to_string()];
        lines.push("at com.example.App.handle(App.java:10)".into());
        lines.push("at com.example.App.dispatch(App.java:20)".into());
        for i in 0..runtime_frames {
            lines.push(format!(
                "at java.base/java.util.stream.Op{}.eval(Op{}.java:{})",
                i,
                i,
                i + 1
            ));
        }
        lines.push("Caused by: java.io.IOException: disk gone".into());
        lines.push("at com.example.Disk.read(Disk.java:77)".into());
        for i in 0..runtime_frames {
            lines.push(format!(
                "at java.base/java.lang.Thread{}.run(Thread.java:{})",
                i,
                i + 1
            ));
        }
        lines.push("... 17 more".into());
        lines.join("\n")
    }

    #[test]
    fn collapse_keeps_chain_heads_and_app_frames() {
        let c = cmp();
        let content = java_chained_trace(30); // 68 lines, way over max of 20
        let (result, stats) = c.compress(&content, 1.0);
        assert!(stats.runtime_frames_collapsed > 0);
        // The signal lines survive:
        assert!(result.compressed.contains("Caused by: java.io.IOException"));
        assert!(result.compressed.contains("com.example.Disk.read"));
        assert!(result.compressed.contains("... 17 more"));
        // Runtime frames collapse behind a marker:
        assert!(result.compressed.contains("frames collapsed]"));
        // The deep runtime tail is gone (frame 25 of the second run existed
        // only past the old 20-line truncation point AND is runtime).
        assert!(!result.compressed.contains("Thread25.run"));
    }

    #[test]
    fn collapse_beats_blind_truncation_on_chain_heads() {
        // With collapse disabled, the old head-truncation loses the
        // `Caused by:` head buried past max_lines; with it enabled, kept.
        let content = java_chained_trace(30);
        let cfg = LogCompressorConfig {
            collapse_runtime_frames: false,
            ..Default::default()
        };
        let (result_off, _) = LogCompressor::new(cfg).compress(&content, 1.0);
        assert!(!result_off.compressed.contains("com.example.Disk.read"));
        let (result_on, _) = cmp().compress(&content, 1.0);
        assert!(result_on.compressed.contains("com.example.Disk.read"));
    }

    #[test]
    fn small_traces_not_collapsed() {
        let c = cmp();
        let content = java_chained_trace(2); // 12 lines, under max of 20
        let (result, stats) = c.compress(&content, 1.0);
        assert_eq!(stats.runtime_frames_collapsed, 0);
        assert!(!result.compressed.contains("frames collapsed]"));
    }

    #[test]
    fn level_classifier_picks_highest_severity_and_ignores_negated_zero() {
        let lc = LevelClassifier::new();
        assert_eq!(
            lc.classify("2026-12-09T10:00:00Z INFO Request failed: timeout"),
            LogLevel::Fail
        );
        assert_eq!(
            lc.classify("2026-12-09T10:00:00Z WARN Fatal error in worker"),
            LogLevel::Error
        );
        // Hyphenated identifier ending in 0 must NOT be treated as a zero count.
        assert_eq!(
            lc.classify("worker-0 ERROR database connection lost"),
            LogLevel::Error
        );
        // Negated/zero summary counts must not classify as Fail/Error.
        assert_eq!(
            lc.classify("Summary: 120 passed, 0 failed, 0 errors"),
            LogLevel::Unknown
        );
        assert_eq!(lc.classify("INFO completed with no errors"), LogLevel::Info);
        // Assertion contrasts ("expected no error, got EOF") must stay Error,
        // while benign success logs ("INFO got response without error") stay Info.
        assert_eq!(
            lc.classify("    auth_test.go:88: expected no error, got EOF"),
            LogLevel::Error
        );
        assert_eq!(
            lc.classify("    auth_test.go:88: got no error; want EOF"),
            LogLevel::Error
        );
        assert_eq!(
            lc.classify("    auth_test.go:88: got no error, but expected EOF"),
            LogLevel::Error
        );
        assert_eq!(
            lc.classify("    auth_test.go:88: got no error (expected EOF)"),
            LogLevel::Error
        );
        assert_eq!(
            lc.classify("    auth_test.go:88: got no error; want アクセス"),
            LogLevel::Error
        );
        assert_eq!(
            lc.classify("INFO health check returned no error (expected)"),
            LogLevel::Info
        );
        assert_eq!(
            lc.classify("INFO health check returned no error and completed as expected"),
            LogLevel::Info
        );
        assert_eq!(
            lc.classify("INFO got response without error"),
            LogLevel::Info
        );
    }

    #[test]
    fn level_classifier_keeps_explicit_level_after_numeric_prefix_id() {
        let lc = LevelClassifier::new();
        for line in [
            "worker 0 ERROR database connection lost",
            "thread 0 ERROR panic in handler",
            "shard 0 FATAL out of memory",
        ] {
            assert_eq!(lc.classify(line), LogLevel::Error, "{line}");
        }
        // Devin counterexamples: an outer level or a noun after the keyword
        // must not turn a worker ID into a count.
        assert_eq!(
            lc.classify("[INFO] worker 0 ERROR database connection lost"),
            LogLevel::Error
        );
        assert_eq!(
            lc.classify("worker 0 ERROR messages exceeded queue capacity"),
            LogLevel::Error
        );
        // Lowercase count phrasing stays a zero count.
        assert_eq!(lc.classify("found 0 errors"), LogLevel::Unknown);
        assert_eq!(
            lc.classify("build finished with 0 failed"),
            LogLevel::Unknown
        );
        // An uppercase level token after a prose `0` is likely a count: it
        // stays Error (so a lone one is kept) but at low confidence, ranked
        // below genuine errors and outside their quota.
        for line in [
            "Summary: 0 ERROR",
            "INFO completed with 0 ERROR entries",
            // A later lower-severity match must not promote the zero count.
            "INFO completed with 0 ERROR entries and 2 WARNING entries",
        ] {
            assert_eq!(
                lc.classify_with_confidence(line),
                (LogLevel::Error, true),
                "{line}"
            );
        }
        // An explicit warning level beside a zero-count ERROR stays a warning.
        assert_eq!(
            lc.classify_with_confidence(
                "WARN: falling back to read-only mode after observing 0 ERROR entries"
            ),
            (LogLevel::Warn, false)
        );
        // A numbered ID before the `0` makes the level explicit.
        for line in [
            "worker 0 ERROR database connection lost",
            "[shard 0 FATAL out of memory",
        ] {
            assert_eq!(
                lc.classify_with_confidence(line),
                (LogLevel::Error, false),
                "{line}"
            );
        }
        // An accepted FAIL is not demoted by a zero-count ERROR, in either order.
        assert_eq!(
            lc.classify_with_confidence("FAIL: expected 0 ERROR entries, found 2"),
            (LogLevel::Fail, false)
        );
        assert_eq!(
            lc.classify_with_confidence("expected 0 ERROR entries: FAIL"),
            (LogLevel::Fail, false)
        );
        // A genuine error elsewhere in the line wins over the `0 ERROR` match.
        assert_eq!(
            lc.classify_with_confidence("worker 0 ERROR then FATAL: disk full"),
            (LogLevel::Error, false)
        );
        assert_eq!(
            lc.classify_with_confidence("ERROR disk full"),
            (LogLevel::Error, false)
        );
    }

    #[test]
    fn zero_count_error_reports_do_not_crowd_out_genuine_error() {
        let mut lines: Vec<String> = Vec::new();
        for report in 0..12 {
            if report == 11 {
                lines.extend((0..5).map(|i| format!("INFO routine step {i} before failure")));
                lines.push("ERROR disk full".into());
                lines.extend((0..5).map(|i| format!("INFO routine step {i} after failure")));
            }
            lines.push("INFO completed with 0 ERROR entries".into());
            lines.extend((0..6).map(|i| format!("INFO routine batch {report}.{i} processed")));
        }
        let content = lines.join("\n");
        let (res, _) = cmp().compress(&content, 1.0);
        assert!(res.compressed.len() < content.len());
        assert!(res.compressed.contains("ERROR disk full"));
    }

    /// Long routine log with `special` lines at the given indices, each far
    /// outside the others' context windows.
    fn routine_log_with(special: &[(usize, String)], len: usize) -> String {
        let mut lines: Vec<String> = (0..len)
            .map(|i| format!("INFO routine batch {i} processed"))
            .collect();
        for (idx, line) in special {
            lines[*idx] = line.clone();
        }
        lines.join("\n")
    }

    fn info_noise_with(needles: &[&str]) -> String {
        let mut lines: Vec<String> = (0..400)
            .map(|i| {
                format!(
                    "2026-11-30T10:00:{:02}Z INFO worker-{} step {i} ok",
                    i % 60,
                    i % 7
                )
            })
            .collect();
        for (j, needle) in needles.iter().enumerate() {
            lines.insert(200 + j, (*needle).to_string());
        }
        lines.join("\n")
    }

    fn ten_genuine_errors_from(start: usize) -> Vec<(usize, String)> {
        (0..10)
            .map(|i| (start + i * 10, format!("ERROR genuine failure {i}")))
            .collect()
    }

    #[test]
    fn spare_error_quota_never_underflows_or_overfills() {
        // max_errors=1 with both endpoints kept: two genuine errors exceed
        // the quota; zero-count reports must not panic or slip in.
        let compressor = LogCompressor::new(LogCompressorConfig {
            max_errors: 1,
            ..LogCompressorConfig::default()
        });
        let mut special = vec![
            (20, "ERROR first genuine".to_string()),
            (150, "ERROR last genuine".to_string()),
        ];
        special.extend([60, 100].map(|i| (i, "INFO completed with 0 ERROR entries".to_string())));
        let (res, _) = compressor.compress(&routine_log_with(&special, 200), 1.0);
        assert!(res.compressed.contains("ERROR first genuine"));
        assert!(res.compressed.contains("ERROR last genuine"));
        assert!(!res.compressed.contains("0 ERROR entries"));

        // Default quota of ten with nine genuine errors: one spare slot admits
        // exactly one of two distant zero-count reports.
        let mut special: Vec<(usize, String)> = ten_genuine_errors_from(20);
        special.pop();
        special.push((150, "INFO first report with 0 ERROR entries".into()));
        special.push((190, "INFO second report with 0 ERROR entries".into()));
        let (res, _) = cmp().compress(&routine_log_with(&special, 230), 1.0);
        assert_eq!(res.compressed.matches("with 0 ERROR entries").count(), 1);
    }

    #[test]
    fn zero_count_report_with_warning_does_not_crowd_out_genuine_error() {
        let mut lines: Vec<String> = Vec::new();
        for report in 0..12 {
            if report == 11 {
                lines.extend((0..5).map(|i| format!("INFO routine step {i} before failure")));
                lines.push("ERROR disk full".into());
                lines.extend((0..5).map(|i| format!("INFO routine step {i} after failure")));
            }
            lines.push("INFO completed with 0 ERROR entries and 2 WARNING entries".into());
            lines.extend((0..6).map(|i| format!("INFO routine batch {report}.{i} processed")));
        }
        let content = lines.join("\n");
        let (res, _) = cmp().compress(&content, 1.0);
        assert!(res.compressed.len() < content.len());
        assert!(res.compressed.contains("ERROR disk full"));
    }

    #[test]
    fn explicit_fail_with_zero_error_count_kept_when_error_quota_full() {
        let mut special = ten_genuine_errors_from(20);
        special.push((180, "FAIL: expected 0 ERROR entries, found 2".into()));
        let (res, _) = cmp().compress(&routine_log_with(&special, 230), 1.0);
        assert!(res
            .compressed
            .contains("FAIL: expected 0 ERROR entries, found 2"));
    }

    #[test]
    fn numbered_worker_error_kept_before_full_error_quota() {
        let mut special = ten_genuine_errors_from(60);
        special.push((20, "worker 0 ERROR database connection lost".into()));
        let (res, _) = cmp().compress(&routine_log_with(&special, 230), 1.0);
        assert!(res
            .compressed
            .contains("worker 0 ERROR database connection lost"));
    }

    #[test]
    fn inline_cr_progress_keeps_earlier_error_segment() {
        let special = [(
            100,
            "ERROR database connection lost\rDownloading 10%\rDownloading 100%".to_string(),
        )];
        let (res, _) = cmp().compress(&routine_log_with(&special, 200), 1.0);
        assert!(res.compressed.contains("ERROR database connection lost"));
        assert!(res.compressed.contains("Downloading 100%"));
        assert!(!res.compressed.contains("Downloading 10%\r"));
    }

    /// `max_errors=3` with two errors before and one after `diagnostic`, all
    /// outside each other's context windows: the error quota is full.
    fn compress_between_full_error_quota(diagnostic: &str) -> String {
        let compressor = LogCompressor::new(LogCompressorConfig {
            max_errors: 3,
            ..LogCompressorConfig::default()
        });
        let special = [
            (20, "ERROR first failure".to_string()),
            (60, "ERROR second failure".to_string()),
            (120, diagnostic.to_string()),
            (180, "ERROR final failure".to_string()),
        ];
        compressor
            .compress(&routine_log_with(&special, 230), 1.0)
            .0
            .compressed
    }

    #[test]
    fn inline_cr_warning_segment_kept_when_error_quota_full() {
        for diagnostic in [
            "WARN: falling back to read-only mode\rERROR retrying",
            "ERROR retrying\rWARN: falling back to read-only mode",
        ] {
            let compressed = compress_between_full_error_quota(diagnostic);
            assert!(
                compressed.contains("WARN: falling back to read-only mode"),
                "{diagnostic:?}: {compressed}"
            );
        }
    }

    #[test]
    fn explicit_warning_with_zero_error_count_kept_when_error_quota_full() {
        let diagnostic = "WARN: falling back to read-only mode after observing 0 ERROR entries";
        assert!(compress_between_full_error_quota(diagnostic).contains(diagnostic));
    }

    #[test]
    fn inline_cr_unclassified_diagnostic_kept_for_fallback() {
        let compressor = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..LogCompressorConfig::default()
        });
        let special = [(
            100,
            "permission denied: /var/lib/postgres/data\rDownloading 100%".to_string(),
        )];
        let (res, _) = compressor.compress(&routine_log_with(&special, 200), 1.0);
        assert!(
            res.compressed
                .contains("permission denied: /var/lib/postgres/data"),
            "{}",
            res.compressed
        );
    }

    /// `\r`-joined lines in a 200-line INFO log (default settings, CCR off):
    /// `(line, segments that must survive, redraw frames that must not)`.
    /// The PR target keeps the whole physical line whenever it keeps the line,
    /// so every non-redraw segment must survive here too; only progress frames
    /// overwritten by the next frame of the same line may go.
    const INLINE_CR_CASES: &[(&str, &[&str], &[&str])] = &[
        // Diagnostic first.
        (
            "ERROR: download aborted\rDownloading 10%\rDownloading 20%\rDownloading 40%",
            &["ERROR: download aborted", "Downloading 40%"],
            &["Downloading 10%", "Downloading 20%"],
        ),
        // Diagnostic in the middle of two redraw runs.
        (
            "Downloading 10%\rDownloading 20%\rERROR: checksum mismatch\rDownloading 30%\rDownloading 90%",
            &["Downloading 20%", "ERROR: checksum mismatch", "Downloading 90%"],
            &["Downloading 10%", "Downloading 30%"],
        ),
        // Redraw run ending in an unlabeled cause after an error.
        (
            "ERROR: download aborted\rDownloading 10%\rDownloading 20%\rDownloading 30%\rDownloading 40%\rpermission denied: /cache/archive",
            &["ERROR: download aborted", "Downloading 40%", "permission denied: /cache/archive"],
            &["Downloading 10%", "Downloading 20%", "Downloading 30%"],
        ),
        // Unlabeled cause last, no labeled diagnostic anywhere.
        (
            "Downloading 10%\rDownloading 50%\rpermission denied: /cache/archive",
            &["Downloading 50%", "permission denied: /cache/archive"],
            &["Downloading 10%"],
        ),
        // Several diagnostics of mixed severity.
        (
            "WARN: slow mirror\rDownloading 10%\rDownloading 20%\rERROR: download aborted\rFAILED: fetch step",
            &["WARN: slow mirror", "Downloading 20%", "ERROR: download aborted", "FAILED: fetch step"],
            &["Downloading 10%"],
        ),
        // Only redraws.
        (
            "Downloading 10%\rDownloading 50%\rDownloading 100%",
            &["Downloading 100%"],
            &["Downloading 10%", "Downloading 50%"],
        ),
        // Redraws with trailing text are not redraws of each other.
        (
            "Downloading 10%\rDownloading 100% done\rcleanup: removed temp files",
            &["Downloading 10%", "Downloading 100% done", "cleanup: removed temp files"],
            &[],
        ),
        // CRLF terminator and a blank segment.
        (
            "ERROR: download aborted\r \rDownloading 10%\rDownloading 40%\r",
            &["ERROR: download aborted", "Downloading 40%\r"],
            &["Downloading 10%"],
        ),
        // Labeled frames are never treated as redraws.
        (
            "WARN: retry 1 of 3\rWARN: retry 2 of 3\rERROR: giving up",
            &["WARN: retry 1 of 3", "WARN: retry 2 of 3", "ERROR: giving up"],
            &[],
        ),
    ];

    #[test]
    fn inline_cr_keeps_every_segment_except_progress_redraws() {
        let compressor = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..LogCompressorConfig::default()
        });
        for (line, keep, drop) in INLINE_CR_CASES {
            let input = routine_log_with(&[(100, line.to_string())], 200);
            let (res, _) = compressor.compress(&input, 1.0);
            let out = &res.compressed;
            assert_eq!(res.original_line_count, 200, "{line:?}");
            for segment in *keep {
                assert!(out.contains(segment), "{line:?} lost {segment:?}:\n{out}");
            }
            for frame in *drop {
                assert!(
                    !out.contains(&format!("{frame}\r")),
                    "{line:?} kept {frame:?}"
                );
            }
        }
    }

    #[test]
    fn zero_count_error_with_prose_warning_uses_spare_error_quota() {
        let warnings = [
            "WARN cache miss",
            "WARN slow mirror",
            "WARN retrying upload",
            "WARN disk nearly full",
            "WARN deprecated flag used",
        ];
        let mut special: Vec<(usize, String)> = warnings
            .iter()
            .enumerate()
            .map(|(i, w)| (10 + 20 * i, w.to_string()))
            .collect();
        let error = "0 ERROR: disk exceeded its warning threshold";
        special.push((160, error.to_string()));
        let compressor = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..LogCompressorConfig::default()
        });
        let (res, _) = compressor.compress(&routine_log_with(&special, 220), 1.0);
        assert!(res.compressed.contains(error), "{}", res.compressed);
    }

    #[test]
    fn short_log_with_inline_cr_returned_verbatim() {
        let mut lines: Vec<String> = (0..48).map(|i| format!("INFO request {i} ok")).collect();
        lines.push("WARN: slow response\rDownloading 100%".into());
        let input = lines.join("\n");
        let compressor = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..LogCompressorConfig::default()
        });
        let (res, _) = compressor.compress(&input, 1.0);
        assert_eq!(res.compressed, input);
        assert_eq!(res.original_line_count, 49);
    }

    #[test]
    fn numeric_prefix_id_error_line_retained_when_only_error() {
        let mut lines: Vec<String> = (0..80)
            .map(|i| format!("worker {} INFO processed batch {i}", i % 4))
            .collect();
        lines.insert(40, "worker 0 ERROR database connection lost".into());
        let (res, _) = cmp().compress(&lines.join("\n"), 1.0);
        assert!(res
            .compressed
            .contains("worker 0 ERROR database connection lost"));
        assert!(res.compressed.len() < lines.join("\n").len());
    }

    #[test]
    fn go_test_failed_run_scoped_per_package_and_does_not_displace_diagnostics() {
        let refs = [
            // Package 1: TestCreate PASSES
            "=== RUN   TestCreate",
            "    api setup passed",
            "--- PASS: TestCreate (0.01s)",
            "ok  \tgithub.com/acme/api\t0.100s",
            // Package 2: TestCreate FAILS
            "=== RUN   TestCreate",
            "    worker_test.go:42: expected status 201, got 500",
            "--- FAIL: TestCreate (0.02s)",
            "FAIL\tgithub.com/acme/worker\t0.200s",
        ];
        let failed = find_failed_go_run_indices(&refs);
        assert_eq!(failed.len(), 1);
        assert!(failed.contains(&4));
        assert!(!failed.contains(&0));
    }

    #[test]
    fn go_test_pass_lines_dropped_while_failure_diagnostic_preserved() {
        let mut lines = Vec::new();
        for i in 0..60 {
            lines.push(format!("=== RUN   TestHandler_{i}"));
            lines.push(format!("--- PASS: TestHandler_{i} (0.01s)"));
        }
        lines.push("=== RUN   TestAuthExpiry".into());
        lines.push("    auth_test.go:88: expected status 401, got 200".into());
        for i in 0..20 {
            lines.push(format!("    ordinary debug log line {i}"));
        }
        lines.push("--- FAIL: TestAuthExpiry (0.03s)".into());
        lines.push("FAIL\tgithub.com/acme/api/auth\t1.421s".into());
        let input = lines.join("\n");
        let (res, _) = cmp().compress(&input, 1.0);
        assert!(res.compressed.contains("=== RUN   TestAuthExpiry"));
        assert!(res
            .compressed
            .contains("auth_test.go:88: expected status 401"));
        assert!(res.compressed.contains("--- FAIL: TestAuthExpiry"));
        assert!(!res.compressed.contains("--- PASS: TestHandler_0"));
    }

    #[test]
    fn inline_cr_progress_collapsed_preserving_crlf_and_double_cr() {
        let raw = "step 1: 10%\rstep 1: 100%\nline2\r\nline3\r\r\nERROR linker failed\r\r\n";
        assert_eq!(
            collapse_inline_cr(raw, &LevelClassifier::new()),
            "step 1: 100%\nline2\r\nline3\r\r\nERROR linker failed\r\r\n"
        );
        assert!(!has_inline_cr("line1\r\nline2\r\r\n"));
        assert!(has_inline_cr("10%\r100%\n"));
        // Through-compressor check: 60 lines with PTY \r\r\n endings keep explicit errors.
        let mut pty_lines: Vec<String> = (0..58)
            .map(|i| format!("INFO building module {i}\r\r"))
            .collect();
        pty_lines.push("Downloading 10%\rDownloading 100%\r\r".into());
        pty_lines.push("ERROR linker failed\r\r".into());
        let pty_input = pty_lines.join("\n");
        let (res, _) = cmp().compress(&pty_input, 1.0);
        assert!(res.compressed.contains("ERROR linker failed"));
    }

    #[test]
    fn unclassified_failure_lines_survive_when_nothing_else_is_selected() {
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..Default::default()
        });
        for needles in [
            &["Killed"][..],
            &["Segmentation fault (core dumped)"][..],
            &["npm ERR! code ELIFECYCLE", "npm ERR! errno 1"][..],
            &["permission denied: /var/lib/postgres/data"][..],
            &["    Reason:       OOMKilled", "    Exit Code:    137"][..],
        ] {
            let (result, _) = c.compress(&info_noise_with(needles), 1.0);
            assert!(
                result.compressed_line_count > 0,
                "{needles:?}: kept nothing"
            );
            for needle in needles {
                assert!(
                    result.compressed.lines().any(|line| line == *needle),
                    "{needle:?} dropped:\n{}",
                    result.compressed
                );
            }
            assert!(result.compressed_line_count < result.original_line_count / 10);
        }
    }

    #[test]
    fn unclassified_lines_differing_only_in_digits_keep_only_the_last_one() {
        // No shape is rare, so shape cannot tell progress noise from a
        // repeated failure: only the last line is kept, not the repeats.
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            error_context_lines: 0,
            ..Default::default()
        });
        let progress: Vec<String> = (0..400)
            .map(|i| format!("progress step {i} of 400"))
            .collect();
        let killed: Vec<String> = (0..400).map(|_| "Killed".to_string()).collect();
        for lines in [progress, killed] {
            let (result, stats) = c.compress(&lines.join("\n"), 1.0);
            let kept: Vec<&str> = result
                .compressed
                .lines()
                .filter(|l| !l.starts_with('['))
                .collect();
            assert_eq!(kept, [lines[399].as_str()], "{}", result.compressed);
            assert!(stats.unclassified_fallback);
        }
    }

    #[test]
    fn last_unclassified_line_is_kept_with_its_context_when_no_shape_is_rare() {
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..Default::default()
        });
        let content = vec!["Killed"; 400].join("\n");
        let (result, _) = c.compress(&content, 1.0);
        // The last line plus the three default context lines before it.
        assert_eq!(result.compressed_line_count, 4, "{}", result.compressed);
    }

    #[test]
    fn fallback_honours_a_line_cap_below_ten() {
        // compute_optimal_k never returns less than 10 for diverse input;
        // the fallback must still stay within max_total_lines.
        let words = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
        ];
        let lines: Vec<String> = (0..60)
            .map(|i| {
                format!(
                    "{} {} {}",
                    words[i % 7],
                    words[(i / 7) % 7],
                    words[(i / 49) % 7]
                )
            })
            .collect();
        let content = lines.join("\n");
        for context in [0, 3] {
            for cap in [0, 1, 5, 9] {
                let c = LogCompressor::new(LogCompressorConfig {
                    enable_ccr: false,
                    error_context_lines: context,
                    max_total_lines: cap,
                    ..Default::default()
                });
                let (result, _) = c.compress(&content, 1.0);
                let kept: Vec<&str> = result
                    .compressed
                    .lines()
                    .filter(|l| !l.starts_with('['))
                    .collect();
                assert!(
                    result.compressed_line_count <= cap && kept.len() <= cap,
                    "context={context} cap={cap}: {}",
                    result.compressed
                );
                if context == 0 {
                    let expected: Vec<&str> =
                        lines[60 - cap..].iter().map(String::as_str).collect();
                    assert_eq!(kept, expected, "cap={cap}");
                } else if cap > 0 {
                    assert!(kept.contains(&lines[59].as_str()), "cap={cap}");
                }
            }
        }
    }

    #[test]
    fn unclassified_outliers_keep_the_latest_lines_when_all_are_distinct() {
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            error_context_lines: 0,
            ..Default::default()
        });
        let words = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
        ];
        let lines: Vec<String> = (0..60)
            .map(|i| {
                format!(
                    "{} {} {}",
                    words[i % 7],
                    words[(i / 7) % 7],
                    words[(i / 49) % 7]
                )
            })
            .collect();
        let (result, _) = c.compress(&lines.join("\n"), 1.0);
        let kept: Vec<&str> = result
            .compressed
            .lines()
            .filter(|l| !l.starts_with('['))
            .collect();
        let expected: Vec<&str> = lines[50..].iter().map(String::as_str).collect();
        assert_eq!(kept, expected);
    }

    #[test]
    fn fallback_excerpt_too_large_for_ccr_returns_the_original() {
        // The excerpt (line 26 plus context) stays above the CCR ratio, so
        // no retrieval marker can be emitted; the repeated `Killed` lines
        // are not one-off outliers and would be dropped unrecoverably.
        let mut lines: Vec<String> = (0..50).map(|_| "INFO waiting".to_string()).collect();
        for line in &mut lines[5..=7] {
            *line = "Killed".to_string();
        }
        lines[26] = format!("permission denied: {}", "x".repeat(600));
        let content = lines.join("\n");
        let store = InMemoryCcrStore::new();
        let (result, stats) = cmp().compress_with_store(&content, 1.0, Some(&store));

        assert!(stats.unclassified_fallback);
        assert!(result.cache_key.is_none());
        assert_eq!(result.compressed, content);
        assert_eq!(result.compressed_line_count, result.original_line_count);
        assert_eq!(result.stats["total"], 50);
        assert_eq!(result.stats["selected"], 50);
        assert_eq!(result.stats["info"], 46);
    }

    #[test]
    fn repeated_unclassified_failure_lines_are_kept() {
        let mut lines: Vec<String> = (0..400)
            .map(|i| format!("2026-11-30T10:00:{:02}Z INFO worker step {i} ok", i % 60))
            .collect();
        for idx in [100, 200, 300] {
            lines[idx] = "Killed".to_string();
        }
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..Default::default()
        });
        let (result, _) = c.compress(&lines.join("\n"), 1.0);
        let killed = result.compressed.lines().filter(|l| *l == "Killed").count();
        assert_eq!(killed, 3, "{}", result.compressed);
        assert!(result.compressed_line_count < result.original_line_count / 10);
    }

    #[test]
    fn fallback_lines_outrank_context_under_the_line_cap() {
        let mut lines: Vec<String> = (0..60).map(|_| "INFO waiting".to_string()).collect();
        lines[16] = "Killed".to_string();
        lines[46] = "permission denied: /var/lib/postgres/data".to_string();
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..Default::default()
        });
        let (result, _) = c.compress(&lines.join("\n"), 1.0);
        let kept: Vec<&str> = result.compressed.lines().collect();

        assert!(kept.contains(&"Killed"), "{}", result.compressed);
        assert!(
            kept.contains(&"permission denied: /var/lib/postgres/data"),
            "{}",
            result.compressed
        );
    }

    #[test]
    fn rarest_fallback_line_survives_when_candidates_exceed_the_cap() {
        let mut lines: Vec<String> = (0..5).map(|_| "Retrying connection".to_string()).collect();
        lines.extend((0..44).map(|_| "INFO waiting".to_string()));
        lines.push("permission denied".to_string());
        let c = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            max_total_lines: 5,
            ..Default::default()
        });
        let (result, _) = c.compress(&lines.join("\n"), 1.0);
        let kept: Vec<&str> = result
            .compressed
            .lines()
            .filter(|l| !l.starts_with('['))
            .collect();

        assert!(kept.contains(&"permission denied"), "{}", result.compressed);
        assert!(kept.len() <= 5, "{}", result.compressed);
    }

    fn compress_without_ccr(input: &str, config: LogCompressorConfig) -> String {
        let compressor = LogCompressor::new(LogCompressorConfig {
            enable_ccr: false,
            ..config
        });
        compressor.compress(input, 1.0).0.compressed
    }

    #[test]
    fn zero_valued_cr_segment_does_not_demote_final_error() {
        let mut special = ten_genuine_errors_from(20);
        special.push((
            180,
            "Retries remaining: 0\rERROR: connection refused".into(),
        ));
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(out.contains("ERROR: connection refused"), "{out}");
    }

    #[test]
    fn spare_warning_slot_does_not_evict_last_error_under_line_cap() {
        let mut special: Vec<(usize, String)> = (0..9)
            .map(|i| (20 + i * 10, format!("ERROR plain failure {i}")))
            .collect();
        special.push((110, "ERROR retrying\rWARN: read-only mode".into()));
        special.push((120, "ERROR deployment aborted".into()));
        let config = LogCompressorConfig {
            max_total_lines: 10,
            error_context_lines: 0,
            ..Default::default()
        };
        let out = compress_without_ccr(&routine_log_with(&special, 200), config);
        assert!(out.contains("ERROR deployment aborted"), "{out}");
    }

    #[test]
    fn inline_cr_numeric_only_changes_are_not_progress_redraws() {
        let special = [
            (60, "Downloading 10%\rDownloading 100%".to_string()),
            (
                101,
                "HTTP 503\rHTTP 200\rERROR unexpected response".to_string(),
            ),
        ];
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(
            out.contains("HTTP 503\rHTTP 200\rERROR unexpected response"),
            "{out}"
        );
        assert!(!out.contains("Downloading 10%\r"), "{out}");
    }

    #[test]
    fn lowercase_error_after_numbered_worker_id_is_kept() {
        let special = [
            (11, "WARN slow response".to_string()),
            (101, "worker 0 error: disk full".to_string()),
        ];
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(out.contains("WARN slow response"), "{out}");
        assert!(out.contains("worker 0 error: disk full"), "{out}");
    }

    #[test]
    fn rust_panic_after_progress_frame_keeps_panic_and_cause() {
        let special = [
            (11, "WARN slow response".to_string()),
            (
                100,
                "Compiling 10%\rthread 'main' panicked at src/main.rs:4:5:".to_string(),
            ),
            (
                101,
                "index out of bounds: the len is 3 but the index is 7".to_string(),
            ),
        ];
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(
            out.contains("thread 'main' panicked at src/main.rs:4:5:"),
            "{out}"
        );
        assert!(out.contains("index out of bounds"), "{out}");
    }

    #[test]
    fn info_progress_frame_does_not_hide_unlabeled_cause() {
        let special = [(
            100,
            "INFO Downloading 10%\rpermission denied: /cache/archive".to_string(),
        )];
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(out.contains("permission denied: /cache/archive"), "{out}");
    }

    #[test]
    fn progress_beside_info_does_not_crowd_out_unlabeled_diagnostic() {
        let mut special = vec![(40, "permission denied: /cache".to_string())];
        let deps = [
            "libc", "zlib", "ssl", "curl", "pcre", "yaml", "lzma", "bzip", "ffi", "gmp",
        ];
        special.extend(
            deps.iter()
                .enumerate()
                .map(|(i, dep)| (60 + i * 12, format!("Downloading 100%\rINFO Cached {dep}"))),
        );
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(out.contains("permission denied: /cache"), "{out}");
    }

    #[test]
    fn zero_count_segment_does_not_outrank_explicit_warning_segment() {
        let mut special: Vec<(usize, String)> = (0..10)
            .map(|i| {
                (
                    10 + i * 15,
                    "INFO completed with 0 ERROR entries\rWARN: retrying".to_string(),
                )
            })
            .collect();
        special.push((185, "WARN: switched to read-only mode".into()));
        let config = LogCompressorConfig {
            max_total_lines: 10,
            ..Default::default()
        };
        let out = compress_without_ccr(&routine_log_with(&special, 200), config);
        assert!(out.contains("WARN: switched to read-only mode"), "{out}");
    }

    #[test]
    fn curl_meter_rows_collapse_while_status_records_stay() {
        let meter = [
            " 42  9.8M   42 4211k    0     0  3150k      0  0:00:03  0:00:01  0:00:02 3150k",
            " 87  9.8M   87 8730k    0     0  4100k      0  0:00:02  0:00:02  0:00:01 4100k",
            "100  9.8M  100  9.8M    0     0  4402k      0  0:00:02  0:00:02 --:--:-- 4402k",
        ]
        .join("\r");
        let special = [
            (60, meter),
            (
                101,
                "HTTP 503\rHTTP 200\rERROR unexpected response".to_string(),
            ),
            (62, "ERROR fetch failed".to_string()),
        ];
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(out.contains("0:00:02  0:00:02 --:--:-- 4402k"), "{out}");
        assert!(!out.contains("3150k\r"), "{out}");
        assert!(out.contains("HTTP 503\rHTTP 200"), "{out}");
    }

    #[test]
    fn percent_in_unlabeled_cause_beside_info_is_still_a_fallback_candidate() {
        let special = [(
            100,
            "INFO Checking cache\rNo space left on device (100% used)".to_string(),
        )];
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(out.contains("No space left on device (100% used)"), "{out}");
    }

    #[test]
    fn timed_http_attempts_are_not_curl_meter_rows() {
        let line = "HTTP 503 total 0:00:03 spent 0:00:02 left 0:00:01\r\
                    HTTP 200 total 0:00:04 spent 0:00:04 left 0:00:00\r\
                    ERROR unexpected response";
        let out = compress_without_ccr(
            &routine_log_with(&[(101, line.to_string())], 200),
            Default::default(),
        );
        assert!(out.contains("HTTP 503 total 0:00:03"), "{out}");
        assert!(out.contains("HTTP 200 total 0:00:04"), "{out}");
    }

    #[test]
    fn distinct_download_frames_beside_info_rank_below_unlabeled_diagnostic() {
        let mut special = vec![(40, "permission denied: /cache".to_string())];
        let deps = [
            "libc", "zlib", "ssl", "curl", "pcre", "yaml", "lzma", "bzip", "ffi", "gmp",
        ];
        special.extend(deps.iter().enumerate().map(|(i, dep)| {
            (
                60 + i * 12,
                format!("Downloading {dep}: 100%\rINFO Cached {dep}"),
            )
        }));
        let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
        assert!(out.contains("permission denied: /cache"), "{out}");
    }

    /// Ten standalone download frames on lines 10..100, then `INFO Checking
    /// cache` and `cause` on one carriage-return line at 180, compressed with
    /// CCR off.
    fn compress_downloads_then_cache_cause(cause: &str) -> String {
        let pkgs = [
            "libc", "zlib", "ssl", "curl", "pcre", "yaml", "lzma", "bzip", "ffi", "gmp",
        ];
        let mut special: Vec<(usize, String)> = pkgs
            .iter()
            .enumerate()
            .map(|(i, pkg)| (10 + i * 10, format!("Downloading {pkg}: 100%")))
            .collect();
        special.push((180, format!("INFO Checking cache\r{cause}")));
        compress_without_ccr(&routine_log_with(&special, 200), Default::default())
    }

    #[test]
    fn numeric_path_in_cause_is_not_a_progress_counter() {
        let cause = "No space left on device: /cache/2026/12";
        let out = compress_downloads_then_cache_cause(cause);
        assert!(out.contains(cause), "{out}");
    }

    #[test]
    fn parent_directory_path_in_cause_is_not_a_progress_counter() {
        let cause = "No space left on device: ../..";
        let out = compress_downloads_then_cache_cause(cause);
        assert!(out.contains(cause), "{out}");
    }

    #[test]
    fn progress_verb_inside_a_diagnostic_is_not_a_progress_frame() {
        let cause = "No space left while updating cache (used: 100%)";
        let out = compress_downloads_then_cache_cause(cause);
        assert!(out.contains(cause), "{out}");
    }

    #[test]
    fn colored_percentage_in_cause_is_not_a_progress_frame() {
        let cause = "No space left on device (used: \x1b[31m100%\x1b[0m)";
        let out = compress_downloads_then_cache_cause(cause);
        assert!(out.contains(cause), "{out}");
    }

    #[test]
    fn colored_download_frames_beside_info_rank_below_unlabeled_diagnostic() {
        let deps = [
            "libc", "zlib", "ssl", "curl", "pcre", "yaml", "lzma", "bzip", "ffi", "gmp",
        ];
        for verb in ["Downloading", "Processing", "Updating"] {
            let mut special = vec![(40, "permission denied: /cache".to_string())];
            special.extend(deps.iter().enumerate().map(|(i, dep)| {
                (
                    60 + i * 12,
                    format!("{verb} {dep}: \x1b[32m100%\x1b[0m\rINFO Cached {dep}"),
                )
            }));
            let out = compress_without_ccr(&routine_log_with(&special, 200), Default::default());
            assert!(out.contains("permission denied: /cache"), "{verb}: {out}");
        }
    }
}
