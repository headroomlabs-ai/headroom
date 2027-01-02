//! Content type detection for multi-format compression.
//!
//! Direct port of `headroom/transforms/content_detector.py`. This module
//! detects the type of tool output content so the upstream
//! `ContentRouter` can dispatch it to the right compressor:
//!
//! - **JsonArray**: Structured JSON data → `SmartCrusher`
//! - **SourceCode**: Python, JavaScript, Go, Rust, etc. → `CodeAwareCompressor`
//! - **SearchResults**: grep / ripgrep output (`file:line:content`)
//! - **BuildOutput**: Compiler / test / lint logs
//! - **GitDiff**: Unified diff format → `DiffCompressor`
//! - **Tabular**: lossless route for tables and human-readable Git status
//! - **Html**: Web pages (needs extraction, not compression)
//! - **PlainText**: Generic fallback
//!
//! Detection is **regex-based** — no ML, no model loading, no I/O.
//! Magika integration lives one level up in `ContentRouter`, not here.
//!
//! # Parity with Python
//!
//! Regex patterns, dispatch order, confidence formulas, and line-count
//! caps are byte-equal with the Python source. Recorded fixtures in
//! `tests/parity/fixtures/content_detector/` lock the output across
//! the bridge.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Map, Value};

/// Content types recognized by the detector. String tags match Python's
/// `ContentType` enum values 1:1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContentType {
    JsonArray,
    SourceCode,
    SearchResults,
    BuildOutput,
    GitDiff,
    Html,
    Tabular,
    PlainText,
}

impl ContentType {
    /// Every variant, in declaration order.
    ///
    /// Rust has no stable reflection over enum variants, so callers that
    /// need to enumerate the set (operator-facing name tables, exhaustive
    /// round-trip tests) would otherwise hand-maintain their own copy and
    /// silently miss a variant added later. Adding a variant without
    /// extending this array is caught by the length annotation, and the
    /// exhaustive `match` in [`ContentType::as_str`] forces the author
    /// into this file in the first place.
    pub const ALL: [ContentType; 8] = [
        ContentType::JsonArray,
        ContentType::SourceCode,
        ContentType::SearchResults,
        ContentType::BuildOutput,
        ContentType::GitDiff,
        ContentType::Html,
        ContentType::Tabular,
        ContentType::PlainText,
    ];

    /// Stable string tag — matches Python's `ContentType.<NAME>.value`.
    pub fn as_str(&self) -> &'static str {
        match self {
            ContentType::JsonArray => "json_array",
            ContentType::SourceCode => "source_code",
            ContentType::SearchResults => "search",
            ContentType::BuildOutput => "build",
            ContentType::GitDiff => "diff",
            ContentType::Html => "html",
            ContentType::Tabular => "tabular",
            ContentType::PlainText => "text",
        }
    }

    /// Operator-facing spelling of this variant: the name a human writes
    /// in configuration. Equal to [`ContentType::as_str`] except where
    /// that tag is abbreviated for Python parity (`search`, `build`,
    /// `diff`, `text`), which are the spellings least likely to be
    /// guessed correctly. Both forms parse — see the `FromStr` impl.
    pub fn natural_name(&self) -> &'static str {
        match self {
            ContentType::JsonArray => "json_array",
            ContentType::SourceCode => "source_code",
            ContentType::SearchResults => "search_results",
            ContentType::BuildOutput => "build_output",
            ContentType::GitDiff => "git_diff",
            ContentType::Html => "html",
            ContentType::Tabular => "tabular",
            ContentType::PlainText => "plain_text",
        }
    }
}

/// Error returned when a string names no [`ContentType`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown content type {0:?}")]
pub struct ParseContentTypeError(String);

/// Parse a [`ContentType`] from either its [`as_str`](ContentType::as_str)
/// tag or its [`natural_name`](ContentType::natural_name).
///
/// Accepting both matters for operator-facing configuration: the
/// abbreviated Python-parity tags (`text`, `search`, `build`, `diff`) are
/// not what a human writes, so a config naming `plain_text` would
/// otherwise parse as nothing and silently do nothing.
impl std::str::FromStr for ContentType {
    type Err = ParseContentTypeError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|ct| ct.as_str() == name || ct.natural_name() == name)
            .ok_or_else(|| ParseContentTypeError(name.to_owned()))
    }
}

/// Result of `detect_content_type`. `metadata` is per-type free-form key/
/// value data — same shape as Python's `dict[str, Any]`. We use
/// `serde_json::Map` so PyO3 can convert it to a Python dict on the
/// boundary without losing type fidelity.
#[derive(Debug, Clone)]
pub struct DetectionResult {
    pub content_type: ContentType,
    pub confidence: f64,
    pub metadata: Map<String, Value>,
}

impl DetectionResult {
    fn new(content_type: ContentType, confidence: f64, metadata: Map<String, Value>) -> Self {
        Self {
            content_type,
            confidence,
            metadata,
        }
    }

    fn plain_text(confidence: f64) -> Self {
        Self::new(ContentType::PlainText, confidence, Map::new())
    }
}

// ─── Regex patterns (compiled once, shared) ───────────────────────────

/// `file:line:` (grep -n style) — first column on a non-blank line.
static SEARCH_RESULT_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[^\s:]+:\d+:").unwrap());

/// Path-shape guard for a matched `file:line:` prefix.
///
/// Ports Python's `_prefix_looks_like_path` (`content_detector.py`), which
/// this implementation was missing. `SEARCH_RESULT_PATTERN` alone also matches
/// ISO-8601 timestamps and XML-ish wrappers, because any run of non-whitespace
/// containing `:<digits>:` satisfies it — including a CMTrace (SCCM/Intune)
/// log record, whose `]LOG]!><time="HH:MM:` follows the message with no
/// intervening space. Misrouting there is not cosmetic: the search compressor
/// keeps only matching lines and drops the rest, so a false positive is data
/// loss.
///
/// Rules out markup tags and `key=value:12:` log prefixes while leaving
/// extensionless paths (`Makefile:12:`, `Dockerfile:3:`) alone.
fn prefix_looks_like_path(prefix: &str) -> bool {
    !prefix.contains('<') && !prefix.contains('>') && !prefix.contains('=')
}

/// Diff-header detection. Recognizes:
/// - `git diff` (`diff --git`, `--- a/`)
/// - merge-commit headers (`diff --combined`, `diff --cc`)
/// - regular hunk headers (`@@ -A,B +C,D @@`)
/// - combined-diff hunk headers (`@@@ ... @@@`)
///
/// Mirrors Python's bug-fix from 2026-04-25 that widened the grammar
/// to handle merge-commit diffs from `git log -p`.
static DIFF_HEADER_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(diff --git|diff --combined |diff --cc |--- a/|@@\s+-\d+,\d+\s+\+\d+,\d+\s+@@|@@@+\s+-\d+(?:,\d+)?\s+(?:-\d+(?:,\d+)?\s+)+\+\d+(?:,\d+)?\s+@@@+)",
    )
    .unwrap()
});

/// Lines starting with `+` or `-` followed by a non-`+`/`-` char (i.e.
/// real change lines, not header lines like `+++ b/file`).
static DIFF_CHANGE_PATTERN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[+-][^+-]").unwrap());

// ─── Code patterns by language ─────────────────────────────────────────

struct CodePatterns {
    name: &'static str,
    patterns: Vec<Regex>,
}

static CODE_PATTERNS: LazyLock<Vec<CodePatterns>> = LazyLock::new(|| {
    vec![
        CodePatterns {
            name: "python",
            patterns: vec![
                Regex::new(r"^\s*(def|class|import|from|async def)\s+\w+").unwrap(),
                Regex::new(r"^\s*@\w+").unwrap(),
                Regex::new(r#"^\s*""""#).unwrap(),
                Regex::new(r"^\s*if __name__\s*==").unwrap(),
            ],
        },
        CodePatterns {
            name: "javascript",
            patterns: vec![
                Regex::new(r"^\s*(function|const|let|var|class|import|export)\s+").unwrap(),
                Regex::new(r"^\s*(async\s+function|=>\s*\{)").unwrap(),
                Regex::new(r"^\s*module\.exports").unwrap(),
            ],
        },
        CodePatterns {
            name: "typescript",
            patterns: vec![
                Regex::new(r"^\s*(interface|type|enum|namespace)\s+\w+").unwrap(),
                // Python uses `pattern.match(line)` which is start-anchored,
                // so this pattern only ever fires on lines literally starting
                // with `:`. We anchor with `^` to keep parity (the `regex`
                // crate's `is_match` is unanchored by default).
                Regex::new(r"^:\s*(string|number|boolean|any|void)\b").unwrap(),
            ],
        },
        CodePatterns {
            name: "go",
            patterns: vec![
                Regex::new(r"^\s*(func|type|package|import)\s+").unwrap(),
                Regex::new(r"^\s*func\s+\([^)]+\)\s+\w+").unwrap(),
            ],
        },
        CodePatterns {
            name: "rust",
            patterns: vec![
                Regex::new(r"^\s*(fn|struct|enum|impl|mod|use|pub)\s+").unwrap(),
                Regex::new(r"^\s*#\[").unwrap(),
            ],
        },
        CodePatterns {
            name: "java",
            patterns: vec![
                Regex::new(r"^\s*(public|private|protected)\s+(class|interface|enum)").unwrap(),
                Regex::new(r"^\s*@\w+").unwrap(),
                Regex::new(r"^\s*package\s+[\w.]+;").unwrap(),
            ],
        },
    ]
});

// ─── Log / build output patterns ───────────────────────────────────────
//
// Order matters: indices 0–1 (`ERROR` and `WARN` family) are treated as
// "error" matches by `try_detect_log`, contributing extra to confidence.
// Same ordering as Python.

static LOG_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(r"(?i)\b(ERROR|FAIL|FAILED|FATAL|CRITICAL)\b").unwrap(),
        Regex::new(r"(?i)\b(WARN|WARNING)\b").unwrap(),
        Regex::new(r"(?i)\b(INFO|DEBUG|TRACE)\b").unwrap(),
        Regex::new(r"^\s*\d{4}-\d{2}-\d{2}").unwrap(),
        Regex::new(r"^\s*\[\d{2}:\d{2}:\d{2}\]").unwrap(),
        Regex::new(r"^={3,}|^-{3,}").unwrap(),
        Regex::new(r"^\s*PASSED|^\s*FAILED|^\s*SKIPPED").unwrap(),
        Regex::new(r"^npm ERR!|^yarn error|^cargo error").unwrap(),
        Regex::new(r"Traceback \(most recent call last\)").unwrap(),
        Regex::new(r"^\s*at\s+[\w.$]+\(").unwrap(),
        // CMTrace record opener — the log format SCCM, MDT and Intune Win32
        // app/script deployments write on Windows. Every record is
        // `<![LOG[message]LOG]!><time="..." date="..." ...>`, which matches
        // none of the patterns above: the timestamp sits in an attribute
        // *after* the message, so the anchored date/time/separator patterns
        // cannot fire, and a record need not contain ERROR/WARN/INFO.
        Regex::new(r"^<!\[LOG\[").unwrap(),
    ]
});

/// The first three `LOG_PATTERNS` match a level word anywhere on the line,
/// which error-handling source code is full of. The rest match the shape of a
/// log line.
const LOG_KEYWORD_PATTERNS: usize = 3;

/// Log-line shapes that only matter when deciding between a log and source
/// code. Mirrors the extra entries in Python's `_LOG_STRUCTURE_PATTERNS`.
static LOG_STRUCTURE_EXTRA_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        // A line that opens with its level: "ERROR: x", "[WARN] x",
        // "error[E0425]: x", "FAIL src/a.test.ts". Not "ERROR = 40", which is
        // an assignment.
        Regex::new(
            r"(?i)^\[?(ERROR|FAIL|FAILED|FATAL|CRITICAL|WARN|WARNING|INFO|DEBUG|TRACE)(\[\w+\])?(\]|:|[ \t]+[^\s=:])",
        )
        .unwrap(),
        // pytest failure lines, shown beside the test's source
        Regex::new(r"^[E>] {3,}\S").unwrap(),
        // Traceback, panic and stack-frame lines that Python's `_LOG_PATTERNS`
        // has and `LOG_PATTERNS` lacks. They only guard here, so the log
        // score above is unchanged. The numbered backtrace frame
        // (`^\s+\d+: \S`) is left out: on its own it cannot be told from an
        // integer-keyed dict entry such as `    400: "invalid_request_error",`,
        // and a real backtrace also has a "stack backtrace:", "panicked at" or
        // "at file:line:col" line, each of which is a log shape by itself.
        Regex::new(r"^\w*(Error|Exception):").unwrap(), // Python exception final line
        Regex::new(r"^\s*at\s+[\w.$/]+\(").unwrap(),    // JPMS module frames
        Regex::new(r"^\s*at async \S").unwrap(),        // Node async frame
        Regex::new(r"^(panic|fatal error): ").unwrap(),  // Go panic opener
        Regex::new(r"^goroutine \d+ \[").unwrap(),
        Regex::new(r"^\t\S+\.go:\d+ \+0x").unwrap(),
        Regex::new(r"^thread '[^']*' panicked at").unwrap(), // Rust panic
        Regex::new(r"^stack backtrace:").unwrap(),
        Regex::new(r"^\s+at \S+:\d+:\d+$").unwrap(),
        Regex::new(r"^Unhandled exception\.").unwrap(), // .NET
        Regex::new(r"^\s*at .+\) in .+:line \d+").unwrap(),
        Regex::new(r"^Caused by: ").unwrap(), // Java
        Regex::new(r"^\s*\.\.\. \d+ more$").unwrap(),
    ]
});

// ─── HTML patterns ─────────────────────────────────────────────────────

static HTML_DOCTYPE_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*<!doctype\s+html").unwrap());
static HTML_TAG_PATTERN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)<html[\s>]").unwrap());
static HTML_HEAD_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<head[\s>]").unwrap());
static HTML_BODY_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<body[\s>]").unwrap());
static HTML_STRUCTURAL_TAGS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)<(div|span|script|style|link|meta|nav|header|footer|aside|article|section|main)[\s>]",
    )
    .unwrap()
});

#[derive(Clone, Copy, PartialEq, Eq)]
enum GitStatusSection {
    Staged,
    Unstaged,
    Untracked,
    Unmerged,
}

fn try_detect_git_status(content: &str) -> Option<DetectionResult> {
    let mut lines = content.lines();
    let first = lines.next()?;
    if !first.starts_with("On branch ")
        && !first.starts_with("HEAD detached at ")
        && !first.starts_with("HEAD detached from ")
    {
        return None;
    }

    let mut has_heading = false;
    let mut has_path = false;
    let mut section = None;
    for line in lines {
        section = match line {
            "Changes to be committed:" => {
                has_heading = true;
                Some(GitStatusSection::Staged)
            }
            "Changes not staged for commit:" => {
                has_heading = true;
                Some(GitStatusSection::Unstaged)
            }
            "Untracked files:" => {
                has_heading = true;
                Some(GitStatusSection::Untracked)
            }
            "Unmerged paths:" => {
                has_heading = true;
                Some(GitStatusSection::Unmerged)
            }
            _ => section,
        };

        if section == Some(GitStatusSection::Untracked)
            && line
                .strip_prefix('\t')
                .is_some_and(|path| !path.trim().is_empty())
        {
            has_path = true;
        } else if matches!(
            section,
            Some(
                GitStatusSection::Staged | GitStatusSection::Unstaged | GitStatusSection::Unmerged
            )
        ) {
            let Some((state, path)) = line.trim_start().split_once(": ") else {
                continue;
            };
            if !path.trim().is_empty()
                && matches!(
                    state,
                    "new file"
                        | "modified"
                        | "deleted"
                        | "renamed"
                        | "copied"
                        | "typechange"
                        | "both modified"
                        | "both added"
                        | "both deleted"
                        | "added by us"
                        | "deleted by us"
                        | "added by them"
                        | "deleted by them"
                )
            {
                has_path = true;
            }
        }
    }

    (has_heading && has_path).then(|| {
        let mut metadata = Map::new();
        metadata.insert("format".into(), Value::String("git_status".into()));
        DetectionResult::new(ContentType::Tabular, 1.0, metadata)
    })
}

// ─── Public entry point ────────────────────────────────────────────────

/// Detect the type of `content` for routing. Mirrors Python's
/// `detect_content_type`.
///
/// Dispatch order (matches Python verbatim):
/// 1. Empty / whitespace-only → `PlainText` confidence 0.0
/// 2. JSON array (highest priority for `SmartCrusher`)
/// 3. Git diff (≥ 0.7 confidence required)
/// 4. HTML (≥ 0.7 confidence required)
/// 5. Human-readable Git status → `Tabular` (lossless)
/// 6. Search results (≥ 0.6 confidence required)
/// 7. Build / log output (≥ 0.5 confidence required), unless it is source code
///    that only mentions errors
/// 8. Source code (≥ 0.5 confidence required)
/// 9. Fallback to `PlainText` confidence 0.5
pub fn detect_content_type(content: &str) -> DetectionResult {
    if content.is_empty() || content.trim().is_empty() {
        return DetectionResult::plain_text(0.0);
    }

    if let Some(r) = try_detect_json(content) {
        return r;
    }
    if let Some(r) = try_detect_diff(content) {
        if r.confidence >= 0.7 {
            return r;
        }
    }
    if let Some(r) = try_detect_html(content) {
        if r.confidence >= 0.7 {
            return r;
        }
    }
    if let Some(r) = try_detect_git_status(content) {
        return r;
    }

    if let Some(r) = try_detect_search(content) {
        if r.confidence >= 0.6 {
            return r;
        }
    }
    if let Some(r) = try_detect_log(content) {
        if r.confidence >= 0.5 {
            return code_behind_log_keywords(content).unwrap_or(r);
        }
    }
    if let Some(r) = try_detect_code(content) {
        if r.confidence >= 0.5 {
            return r;
        }
    }
    DetectionResult::plain_text(0.5)
}

/// Quick check: is `content` a JSON array of dictionaries (the format
/// `SmartCrusher` natively handles)? Convenience wrapper around
/// `detect_content_type`.
pub fn is_json_array_of_dicts(content: &str) -> bool {
    let result = detect_content_type(content);
    if result.content_type != ContentType::JsonArray {
        return false;
    }
    result
        .metadata
        .get("is_dict_array")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

// ─── Per-type detection helpers ────────────────────────────────────────

fn try_detect_json(content: &str) -> Option<DetectionResult> {
    let trimmed = content.trim();
    if !trimmed.starts_with('[') {
        return None;
    }
    let parsed: Value = serde_json::from_str(trimmed).ok()?;
    let arr = parsed.as_array()?;
    let item_count = arr.len();
    let is_dict_array = !arr.is_empty() && arr.iter().all(|v| v.is_object());
    let confidence = if is_dict_array { 1.0 } else { 0.8 };
    Some(DetectionResult::new(
        ContentType::JsonArray,
        confidence,
        json!({
            "item_count": item_count,
            "is_dict_array": is_dict_array,
        })
        .as_object()
        .cloned()
        .unwrap(),
    ))
}

fn try_detect_diff(content: &str) -> Option<DetectionResult> {
    // Window: 500 lines (extended from 50 in Python's 2026-04-25 fix).
    let mut header_matches: u32 = 0;
    let mut change_matches: u32 = 0;
    for line in content.split('\n').take(500) {
        if DIFF_HEADER_PATTERN.is_match(line) {
            header_matches += 1;
        }
        if DIFF_CHANGE_PATTERN.is_match(line) {
            change_matches += 1;
        }
    }
    if header_matches == 0 {
        return None;
    }
    // Same formula as Python: 0.5 + 0.2 * headers + 0.05 * changes, capped at 1.0
    let confidence =
        (0.5 + (header_matches as f64) * 0.2 + (change_matches as f64) * 0.05).min(1.0);
    Some(DetectionResult::new(
        ContentType::GitDiff,
        confidence,
        json!({
            "header_matches": header_matches,
            "change_lines": change_matches,
        })
        .as_object()
        .cloned()
        .unwrap(),
    ))
}

fn try_detect_html(content: &str) -> Option<DetectionResult> {
    // Sample first 3000 chars (byte-indexed; matches Python's str slice
    // for ASCII inputs which is the common HTML case).
    let sample: &str = if content.len() > 3000 {
        // Find the last char-boundary <= 3000 so we don't slice mid-codepoint.
        let mut cutoff = 3000;
        while !content.is_char_boundary(cutoff) {
            cutoff -= 1;
        }
        &content[..cutoff]
    } else {
        content
    };

    let has_doctype = HTML_DOCTYPE_PATTERN.is_match(sample);
    let has_html_tag = HTML_TAG_PATTERN.is_match(sample);
    let has_head = HTML_HEAD_PATTERN.is_match(sample);
    let has_body = HTML_BODY_PATTERN.is_match(sample);
    let structural_matches = HTML_STRUCTURAL_TAGS.find_iter(sample).count() as u32;

    if !has_doctype && !has_html_tag && structural_matches < 3 {
        return None;
    }

    let mut confidence = 0.0_f64;
    if has_doctype {
        confidence += 0.5;
    }
    if has_html_tag {
        confidence += 0.3;
    }
    if has_head {
        confidence += 0.1;
    }
    if has_body {
        confidence += 0.1;
    }
    confidence += (structural_matches as f64 * 0.03).min(0.3);
    confidence = confidence.min(1.0);

    if confidence < 0.5 {
        return None;
    }
    Some(DetectionResult::new(
        ContentType::Html,
        confidence,
        json!({
            "has_doctype": has_doctype,
            "has_html_tag": has_html_tag,
            "structural_tags": structural_matches,
        })
        .as_object()
        .cloned()
        .unwrap(),
    ))
}

fn try_detect_search(content: &str) -> Option<DetectionResult> {
    let lines: Vec<&str> = content.split('\n').take(100).collect();
    if lines.is_empty() {
        return None;
    }
    let mut matching_lines: u32 = 0;
    for line in &lines {
        if !line.trim().is_empty()
            && SEARCH_RESULT_PATTERN.is_match(line)
            && prefix_looks_like_path(line.split(':').next().unwrap_or(""))
        {
            matching_lines += 1;
        }
    }
    if matching_lines == 0 {
        return None;
    }
    let non_empty_lines = lines.iter().filter(|l| !l.trim().is_empty()).count() as u32;
    if non_empty_lines == 0 {
        return None;
    }
    let ratio = matching_lines as f64 / non_empty_lines as f64;
    if ratio < 0.3 {
        return None;
    }
    let confidence = (0.4 + ratio * 0.6).min(1.0);
    Some(DetectionResult::new(
        ContentType::SearchResults,
        confidence,
        json!({
            "matching_lines": matching_lines,
            "total_lines": non_empty_lines,
        })
        .as_object()
        .cloned()
        .unwrap(),
    ))
}

fn try_detect_log(content: &str) -> Option<DetectionResult> {
    let lines: Vec<&str> = content.split('\n').take(200).collect();
    if lines.is_empty() {
        return None;
    }
    let mut pattern_matches: u32 = 0;
    let mut error_matches: u32 = 0;
    for line in &lines {
        for (i, pattern) in LOG_PATTERNS.iter().enumerate() {
            if pattern.is_match(line) {
                pattern_matches += 1;
                if i < 2 {
                    error_matches += 1;
                }
                break; // one pattern per line is enough
            }
        }
    }
    if pattern_matches == 0 {
        return None;
    }
    let non_empty_lines = lines.iter().filter(|l| !l.trim().is_empty()).count() as u32;
    if non_empty_lines == 0 {
        return None;
    }
    let ratio = pattern_matches as f64 / non_empty_lines as f64;
    if ratio < 0.1 {
        return None;
    }
    let confidence = (0.3 + ratio * 0.5 + (error_matches as f64) * 0.05).min(1.0);
    Some(DetectionResult::new(
        ContentType::BuildOutput,
        confidence,
        json!({
            "pattern_matches": pattern_matches,
            "error_matches": error_matches,
            "total_lines": non_empty_lines,
        })
        .as_object()
        .cloned()
        .unwrap(),
    ))
}

/// Source code that only looked like a log because it mentions errors. Mirrors
/// Python's `_code_behind_log_keywords`: the code verdict wins only when no line
/// has the shape of a log line, because test failures and tracebacks quote
/// source code but are still logs.
fn code_behind_log_keywords(content: &str) -> Option<DetectionResult> {
    let has_log_structure = content.split('\n').take(200).any(|line| {
        LOG_PATTERNS[LOG_KEYWORD_PATTERNS..]
            .iter()
            .chain(LOG_STRUCTURE_EXTRA_PATTERNS.iter())
            .any(|pattern| pattern.is_match(line))
    });
    if has_log_structure {
        return None;
    }
    try_detect_code(content).filter(|r| r.confidence >= 0.5)
}

fn try_detect_code(content: &str) -> Option<DetectionResult> {
    let lines: Vec<&str> = content.split('\n').take(100).collect();
    if lines.is_empty() {
        return None;
    }
    // Short scripts may have too few keyword matches to identify the language.
    if super::code_compressor::has_shell_shebang(lines[0]) {
        return Some(DetectionResult::new(
            ContentType::SourceCode,
            0.95,
            json!({"language": "bash"}).as_object().cloned().unwrap(),
        ));
    }

    // Track scores in **first-match insertion order** to mirror Python's
    // dict semantics. Python:
    //
    //   language_scores: dict[str, int] = {}
    //   ...
    //   best_lang = max(language_scores, key=lambda k: language_scores[k])
    //
    // - Languages are inserted into the dict the first time they match a
    //   line, so the dict's iteration order is the order languages first
    //   showed up — NOT registration order.
    // - `max(...)` returns the FIRST element with the maximum value when
    //   multiple keys tie, per the language spec.
    //
    // We replicate both with a Vec and a manual `find(score == max)` for
    // the first-on-tie tie-break (Rust's `max_by` returns LAST on ties).
    let mut language_scores: Vec<(&'static str, u32)> = Vec::new();

    for line in &lines {
        for cp in CODE_PATTERNS.iter() {
            for pattern in &cp.patterns {
                if pattern.is_match(line) {
                    if let Some(entry) = language_scores.iter_mut().find(|(n, _)| *n == cp.name) {
                        entry.1 += 1;
                    } else {
                        language_scores.push((cp.name, 1));
                    }
                    break;
                }
            }
        }
    }

    if language_scores.is_empty() {
        return None;
    }
    let max_score = language_scores.iter().map(|x| x.1).max().unwrap_or(0);
    let (best_lang, best_score) = *language_scores
        .iter()
        .find(|x| x.1 == max_score)
        .expect("language_scores non-empty");
    if best_score < 3 {
        return None;
    }
    let non_empty_lines = lines.iter().filter(|l| !l.trim().is_empty()).count() as u32;
    let ratio = best_score as f64 / non_empty_lines.max(1) as f64;
    let confidence = (0.4 + ratio * 0.4 + (best_score as f64) * 0.02).min(1.0);
    Some(DetectionResult::new(
        ContentType::SourceCode,
        confidence,
        json!({
            "language": best_lang,
            "pattern_matches": best_score,
        })
        .as_object()
        .cloned()
        .unwrap(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_returns_plain_text_zero_confidence() {
        let r = detect_content_type("");
        assert_eq!(r.content_type, ContentType::PlainText);
        assert_eq!(r.confidence, 0.0);
    }

    #[test]
    fn whitespace_only_returns_plain_text_zero_confidence() {
        let r = detect_content_type("   \n\t  ");
        assert_eq!(r.content_type, ContentType::PlainText);
        assert_eq!(r.confidence, 0.0);
    }

    #[test]
    fn json_array_of_dicts_high_confidence() {
        let r = detect_content_type(r#"[{"id": 1}, {"id": 2}]"#);
        assert_eq!(r.content_type, ContentType::JsonArray);
        assert_eq!(r.confidence, 1.0);
        assert_eq!(
            r.metadata.get("is_dict_array").unwrap().as_bool(),
            Some(true)
        );
        assert_eq!(r.metadata.get("item_count").unwrap().as_u64(), Some(2));
    }

    #[test]
    fn json_array_of_scalars_lower_confidence() {
        let r = detect_content_type(r#"[1, 2, 3]"#);
        assert_eq!(r.content_type, ContentType::JsonArray);
        assert_eq!(r.confidence, 0.8);
        assert_eq!(
            r.metadata.get("is_dict_array").unwrap().as_bool(),
            Some(false)
        );
    }

    #[test]
    fn empty_json_array_not_dict_array() {
        let r = detect_content_type("[]");
        assert_eq!(r.content_type, ContentType::JsonArray);
        assert_eq!(r.confidence, 0.8);
        assert_eq!(
            r.metadata.get("is_dict_array").unwrap().as_bool(),
            Some(false)
        );
    }

    #[test]
    fn json_object_falls_through_to_text() {
        // Detector only handles arrays.
        let r = detect_content_type(r#"{"id": 1}"#);
        assert_eq!(r.content_type, ContentType::PlainText);
    }

    #[test]
    fn search_results_detected() {
        let content =
            "src/main.py:42:def process():\nsrc/util.py:13:    return None\nlib/x.py:7:class X:";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::SearchResults);
        assert!(r.confidence >= 0.6);
    }

    #[test]
    fn git_status_with_staged_unstaged_and_untracked_paths_is_tabular() {
        let content = "\
On branch feature/status
Changes to be committed:
  (use \"git restore --staged <file>...\" to unstage)
\tnew file:   staged file.txt

Changes not staged for commit:
  (use \"git add <file>...\" to update what will be committed)
\tmodified:   path with spaces.txt

Untracked files:
  (use \"git add <file>...\" to include in what will be committed)
\tuntracked path.txt
";
        let result = detect_content_type(content);
        assert_eq!(result.content_type, ContentType::Tabular);
        assert_eq!(
            result.metadata.get("format").and_then(Value::as_str),
            Some("git_status")
        );
    }

    #[test]
    fn untracked_only_git_status_is_tabular() {
        let content = "\
On branch feature/status

Untracked files:
  (use \"git add <file>...\" to include in what will be committed)
\tuntracked path with spaces.txt
\tuntracked α.rs
";
        let result = detect_content_type(content);
        assert_eq!(result.content_type, ContentType::Tabular);
        assert_eq!(
            result.metadata.get("format").and_then(Value::as_str),
            Some("git_status")
        );
    }

    #[test]
    fn ordinary_bullet_list_is_not_git_status() {
        let prose = "The branch has many changes:\n- modified: item one\n- modified: item two";
        assert_eq!(
            detect_content_type(prose).content_type,
            ContentType::PlainText
        );
    }

    #[test]
    fn git_diff_detected() {
        let content = "\
diff --git a/foo.py b/foo.py
--- a/foo.py
+++ b/foo.py
@@ -1,3 +1,4 @@
 def hello():
-    print('hi')
+    print('hello')
+    print('world')
";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::GitDiff);
        assert!(r.confidence >= 0.7);
    }

    #[test]
    fn html_doctype_detected() {
        let content = "\
<!DOCTYPE html>
<html>
<head><title>X</title></head>
<body><div>hi</div></body>
</html>";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::Html);
        assert!(r.confidence >= 0.7);
    }

    #[test]
    fn build_output_detected() {
        let content = "\
[INFO] Starting build
[INFO] Compiling 42 sources
[ERROR] Compilation failed
[WARN] Deprecated API
FAILED test_one
PASSED test_two
";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::BuildOutput);
        assert!(r.confidence >= 0.5);
    }

    #[test]
    fn error_heavy_source_is_code_not_build_output() {
        let content = "\
from json import loads
import logging

class LoadError(Exception):
    pass

def load(path):
    try:
        return loads(open(path).read())
    except ValueError as error:
        logging.error(\"bad settings: %s\", error)
        raise LoadError(path) from error

def load_or_default(path):
    try:
        return load(path)
    except LoadError as error:
        logging.warning(\"using defaults: %s\", error)
        return {}
";
        assert!(try_detect_log(content).unwrap().confidence >= 0.5);
        assert_eq!(
            detect_content_type(content).content_type,
            ContentType::SourceCode
        );
    }

    #[test]
    fn integer_keyed_dict_is_not_a_backtrace_frame() {
        let content = "\
from json import loads
import logging

class LoadError(Exception):
    pass

def load(path):
    try:
        return loads(open(path).read())
    except ValueError as error:
        logging.error(\"bad settings: %s\", error)
        raise LoadError(path) from error

ERROR_TYPES: dict[int, str] = {
    400: \"invalid_request_error\",
    401: \"authentication_error\",
    403: \"permission_error\",
    429: \"rate_limit_error\",
}
";
        assert!(try_detect_log(content).unwrap().confidence >= 0.5);
        assert_eq!(
            detect_content_type(content).content_type,
            ContentType::SourceCode
        );
    }

    #[test]
    fn rust_backtraces_are_not_source_code() {
        let backtrace = "\
thread 'main' panicked at src/settings.rs:42:10:
called `Result::unwrap()` on an `Err` value: LoadError(\"settings.json\")
stack backtrace:
   0: rust_begin_unwind
             at /rustc/59807616e/library/std/src/panicking.rs:697:5
   1: core::panicking::panic_fmt
             at /rustc/59807616e/library/core/src/panicking.rs:75:14
   2: core::result::unwrap_failed
             at /rustc/59807616e/library/core/src/result.rs:1704:5
   3: app::settings::load
             at ./src/settings.rs:42:10
   4: app::main
             at ./src/main.rs:7:20
note: Some details are omitted, run with `RUST_BACKTRACE=full` for a verbose backtrace.
"
        .to_string();
        // Frames cut out of the middle of a backtrace built without debug info.
        let frames_only: String = (0..12)
            .map(|i| format!("  {i:>2}: app::settings::load_error_{i}\n"))
            .collect();
        // `LOG_PATTERNS` has no backtrace shapes, so unlike Python these do
        // not score as build output here. What the guard owes them is that
        // they are never promoted to source code.
        for log in [backtrace, frames_only] {
            assert_ne!(
                detect_content_type(&log).content_type,
                ContentType::SourceCode,
                "{log}"
            );
        }
    }

    #[test]
    fn logs_that_quote_code_stay_build_output() {
        let pytest = "    def test_load():
        from settings import load
>       assert load(1) == {}
E       settings.LoadError: error in 1.json
"
        .repeat(5);
        let bare_levels = "ERROR: step failed\nimport batch done\n".repeat(15);
        let rustc = "error[E0432]: unresolved import `a::b`\nuse a::b;\n    ^^^^\n".repeat(6);
        // `python -m compileall -q` on files whose `def` line lacks its colon.
        let compileall = "*** Error compiling 'pkg/a.py'...
  File \"pkg/a.py\", line 4
    def load(path)
                  ^
SyntaxError: expected ':'

"
        .repeat(6);
        for log in [pytest, bare_levels, rustc, compileall] {
            // Only a guard while the code check would also accept the sample.
            assert!(try_detect_code(&log).unwrap().confidence >= 0.5);
            assert_eq!(
                detect_content_type(&log).content_type,
                ContentType::BuildOutput,
                "{log}"
            );
        }
    }

    #[test]
    fn shell_shebang_with_crlf() {
        let result =
            detect_content_type("#!/usr/bin/env -S bash -e\r\ncd build\r\nexec make all\r\n");
        assert_eq!(result.content_type, ContentType::SourceCode);
        assert_eq!(result.metadata["language"], "bash");
    }

    #[test]
    fn shell_shebang_identifies_short_scripts() {
        for header in [
            "#!/bin/bash",
            "#!/bin/sh -e",
            "#!/usr/bin/env bash",
            "#!/usr/bin/env -S sh -e",
            "#!/usr/bin/env -S bash # use Bash from PATH",
            "#!/usr/bin/env -S \"/opt/my bin/bash\" -e",
            "#!/usr/bin/env -S -- bash",
            "#!/usr/bin/env -S -- X=1 /bin/bash",
            "#!/usr/bin/env -S X=foo#bar bash",
            "#!/usr/bin/env -S \"bash\"",
            "#!/usr/bin/env -S \"/bin/bash\" -e",
            "#!/usr/bin/env -S -u HOME -C /tmp -i FOO=1 bash",
        ] {
            let result = detect_content_type(&format!("{header}\ncd build\nexec make all"));
            assert_eq!(result.content_type, ContentType::SourceCode);
            assert_eq!(result.metadata["language"], "bash");
        }
        for header in [
            "#!/usr/bin/other bash",
            "#!/bin/bashful",
            "#!/usr/bin/env -S -u X node bash",
            "#!/usr/bin/env -S -C bash node",
            "#!/usr/bin/env -S \"node bash\"",
            "#!/usr/bin/env -S node # bash",
            "#!/usr/bin/env -S X=1 # bash",
            "#!/usr/bin/env -S -- node bash",
            "#!/usr/bin/env -S -- -i bash",
            "#!/usr/bin/env -S #/bin/bash",
            "#!/usr/bin/env -S X=a\x0bnode bash",
            "#!/usr/bin/env -S X=a\x0cnode bash",
            "#!/usr/bin/env -S X=a\rnode bash",
            "Documentation\n#!/bin/bash",
        ] {
            assert_eq!(
                detect_content_type(header).content_type,
                ContentType::PlainText
            );
        }
    }

    #[test]
    fn python_code_detected() {
        let content = "\
import os
from typing import Any

def process(data):
    return data

class Service:
    def __init__(self):
        pass

    @property
    def x(self):
        return 1

if __name__ == '__main__':
    process({})
";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::SourceCode);
        assert_eq!(r.metadata.get("language").unwrap().as_str(), Some("python"));
    }

    #[test]
    fn rust_code_detected() {
        let content = "\
use std::sync::Arc;

#[derive(Debug)]
pub struct Foo {
    bar: u32,
}

pub fn baz() -> u32 {
    42
}

impl Foo {
    pub fn new() -> Self {
        Self { bar: 0 }
    }
}
";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::SourceCode);
        assert_eq!(r.metadata.get("language").unwrap().as_str(), Some("rust"));
    }

    #[test]
    fn go_code_detected() {
        let content = "\
package main

import \"fmt\"

func main() {
    fmt.Println(\"hello\")
}

type Service struct{}

func (s *Service) Do() {}

func helper() {}
";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::SourceCode);
        assert_eq!(r.metadata.get("language").unwrap().as_str(), Some("go"));
    }

    #[test]
    fn fallback_to_plain_text() {
        let content = "Just some random text without any special structure.";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::PlainText);
        assert_eq!(r.confidence, 0.5);
    }

    #[test]
    fn is_json_array_of_dicts_true_path() {
        assert!(is_json_array_of_dicts(r#"[{"a": 1}, {"a": 2}]"#));
    }

    #[test]
    fn is_json_array_of_dicts_scalars_returns_false() {
        assert!(!is_json_array_of_dicts(r#"[1, 2, 3]"#));
    }

    #[test]
    fn is_json_array_of_dicts_object_returns_false() {
        assert!(!is_json_array_of_dicts(r#"{"a": 1}"#));
    }

    #[test]
    fn is_json_array_of_dicts_empty_returns_false() {
        // Empty array is JsonArray but not is_dict_array.
        assert!(!is_json_array_of_dicts("[]"));
    }

    #[test]
    fn diff_low_confidence_does_not_short_circuit() {
        // Single header with no change lines yields 0.7 — borderline.
        // Should still register as diff (>= 0.7 threshold).
        let content = "diff --git a/x b/x\n";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::GitDiff);
    }

    #[test]
    fn html_below_threshold_falls_through() {
        // Just one structural tag — not enough.
        let r = detect_content_type("<div>hello</div>");
        assert_ne!(r.content_type, ContentType::Html);
    }

    #[test]
    fn content_type_string_tags_match_python() {
        assert_eq!(ContentType::JsonArray.as_str(), "json_array");
        assert_eq!(ContentType::SourceCode.as_str(), "source_code");
        assert_eq!(ContentType::SearchResults.as_str(), "search");
        assert_eq!(ContentType::BuildOutput.as_str(), "build");
        assert_eq!(ContentType::GitDiff.as_str(), "diff");
        assert_eq!(ContentType::Html.as_str(), "html");
        assert_eq!(ContentType::PlainText.as_str(), "text");
    }

    /// One CMTrace record: `<![LOG[msg]LOG]!><time="..." date="..." ...>`.
    fn cmtrace_record(message: &str, sec: usize) -> String {
        format!(
            "<![LOG[{message}]LOG]!><time=\"10:00:{sec:02}.000-0\" date=\"01-15-2026\" \
             component=\"ExampleCorp_SampleApp_1.0.0_x64_B1\" context=\"SYSTEM\" type=\"1\" \
             thread=\"4242\" file=\"install.ps1\">"
        )
    }

    /// Dividers alternating with messages — the dividers are what used to make
    /// this content look like grep output.
    fn cmtrace_records() -> Vec<String> {
        let messages = [
            "Starting deployment of SampleApp 1.0.0",
            "Detection rule evaluated, not installed",
            "Downloading package from content source",
            "Extracting files to target directory",
            "Registering application components",
            "Starting service SampleAppSvc",
            "Writing uninstall registry entries",
            "Deployment completed with exit code 0",
        ];
        let mut records = Vec::new();
        for (i, message) in messages.iter().enumerate() {
            records.push(cmtrace_record(&"=".repeat(75), i * 2));
            records.push(cmtrace_record(message, i * 2 + 1));
        }
        records
    }

    #[test]
    fn multiline_cmtrace_detects_as_build_output() {
        let r = detect_content_type(&cmtrace_records().join("\n"));
        assert_eq!(r.content_type, ContentType::BuildOutput);
        assert!(r.confidence >= 0.5);
    }

    #[test]
    fn single_line_cmtrace_detects_as_build_output() {
        // How Intune actually writes them: records run together with no
        // separators. This form never reaches the search detector, so it failed
        // purely on the missing LOG_PATTERNS signal.
        let r = detect_content_type(&cmtrace_records().concat());
        assert_eq!(r.content_type, ContentType::BuildOutput);
    }

    #[test]
    fn cmtrace_divider_is_rejected_by_the_path_shape_guard() {
        // The bare pattern *does* match a CMTrace divider - that is the whole
        // problem. What rejects it is `prefix_looks_like_path`, ported here
        // from Python, which this implementation previously lacked.
        let divider = cmtrace_record(&"=".repeat(75), 0);
        assert!(SEARCH_RESULT_PATTERN.is_match(&divider));
        assert!(!prefix_looks_like_path(
            divider.split(':').next().unwrap_or("")
        ));
    }

    #[test]
    fn path_shape_guard_matches_python_rules() {
        // Mirrors Python's `_prefix_looks_like_path`: no `<`, `>` or `=`.
        assert!(prefix_looks_like_path("src/main.py"));
        assert!(prefix_looks_like_path("Makefile"));
        assert!(!prefix_looks_like_path("<current_datetime"));
        assert!(!prefix_looks_like_path("key=value"));
    }

    #[test]
    fn grep_output_still_detects_as_search_results() {
        let content = "src/main.py:42:def process():\n\
                       src/util.py:13:    return None\n\
                       lib/x.py:7:class X:\n\
                       tests/test_a.py:3:    assert True";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::SearchResults);
    }

    #[test]
    fn extensionless_grep_paths_still_detected() {
        let content = "Makefile:12:\tpytest -q\n\
                       Dockerfile:3:RUN apt-get update\n\
                       Jenkinsfile:88:    sh 'make test'";
        let r = detect_content_type(content);
        assert_eq!(r.content_type, ContentType::SearchResults);
    }
}
