//! Line-numbered views of source code are routed as code, not prose.
//!
//! `Read`, `cat -n`, `nl -ba` and `grep -n` put a line number in front of
//! every line. The prefix hides the code from [`detect_content_type`], whose
//! patterns are anchored at the line start, so such views come back as
//! [`ContentType::PlainText`]. The live zone hands plain text to Kompress, a
//! prose model that drops low-salience words, and in code those are keywords
//! such as `for`, `in` and `if` (#5113).
//!
//! [`detect_routing_content_type`] re-checks a `PlainText` verdict on the
//! text without its line numbers. It ports `_try_detect_code_view` from
//! `headroom/transforms/content_router.py`, so both proxies route a numbered
//! view the same way. `tests/parity/code_view_routing/cases.json` holds the
//! shared cases. [`detect_content_type`] itself is unchanged: it stays the
//! parity port of the Python regex detector.
//!
//! Only the verdict changes. The compressors still get the original text,
//! line numbers included.

use std::sync::LazyLock;

use regex::Regex;

use super::content_detector::{
    detect_content_type, matches_code_pattern, try_detect_code, ContentType, DetectionResult,
    CODE_MIN_CONFIDENCE,
};

/// Line-number prefix of a numbered view: Claude Code `Read` (`  12→`),
/// `cat -n` / `nl -ba` (`  12\t`) and `grep -n` on one file (`12:` hits,
/// `12-` context lines), optionally behind the `path:` / `path-` that
/// multi-file grep prints.
static VIEW_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:[^\s:]+[:-])?\s*(\d+)(→|\t|:|-)").unwrap());
static DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d$").unwrap());
/// CommonMark fence: a run of 3+ backticks or tildes, then an optional info
/// string.
static FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*(`{3,}|~{3,})\s*(\S*)").unwrap());
static FENCE_ANYWHERE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"`{3,}|~{3,}").unwrap());
static MARKDOWN_HEADING: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#{1,6} \S").unwrap());
/// The line boundaries of Python's `str.splitlines`.
static LINE_BREAK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\r\n|[\n\r\x0b\x0c\x1c-\x1e\u{85}\u{2028}\u{2029}]").unwrap());

/// What may precede a Markdown fence on its line: indentation, blockquote
/// and list markers (`` > ```text ``, `` - ```text ``, `` 1. ```text ``).
const FENCE_CONTAINER_CHARS: &str = " \t>*+-.)0123456789";

const MIN_LINES: usize = 3;
const MIN_NUMBERED_FRACTION: f64 = 0.8;
/// Bounds how many pieces of one view reach the full detector.
const MAX_FENCE_PIECES: usize = 4;

/// The content type that decides which compressor a block is sent to:
/// [`detect_content_type`], with line-numbered views of source code read as
/// [`ContentType::SourceCode`] instead of [`ContentType::PlainText`].
pub fn detect_routing_content_type(content: &str) -> DetectionResult {
    let detected = detect_content_type(content);
    if detected.content_type != ContentType::PlainText {
        return detected;
    }
    detect_code_view(content).unwrap_or(detected)
}

/// `SourceCode` when nearly every line of `content` is numbered and the text
/// behind the numbers is code. Numbered prose (Markdown, reports) is `None`.
///
/// Only the text outside fenced examples is judged: a guide's code examples
/// do not make it code, and a log pasted into a docstring does not hide the
/// code around it.
fn detect_code_view(content: &str) -> Option<DetectionResult> {
    let view = NumberedView::parse(content)?;
    let body = &view.body;

    // A view that starts past line 1 may start inside an example. Try both
    // readings of its first bare fence; either one finding code is enough,
    // since compressing code corrupts it while sparing prose only forgoes
    // savings.
    let readings: &[bool] = if view.starts_at_line_one {
        &[false]
    } else {
        &[false, true]
    };
    for &first_bare_fence_closes in readings {
        if let Some(r) = detect_code(&outside_fences(body, first_bare_fence_closes)) {
            return Some(as_code_view(r));
        }
    }

    let inline_fence = has_inline_fence(body);
    if inline_fence {
        // Source with a fence in a string or comment: CommonMark pairing
        // misreads its closer as an opener, so also read every marker line
        // as a toggle.
        let outside: Vec<&str> = split_at_fence_markers(body)
            .into_iter()
            .step_by(2)
            .flatten()
            .collect();
        if let Some(r) = detect_code(&outside) {
            return Some(as_code_view(r));
        }
    }

    // Fence parsing can be fooled (a fence inside a string literal, a view
    // that skips lines), so code safety must not depend on it: judge each
    // piece between fence markers alone. Any piece of code is enough, unless
    // the text outside fences is a Markdown document. A Markdown fence starts
    // its line, so a marker mid-line means source, whatever a licence header
    // looks like.
    if !inline_fence && has_markdown_heading(&outside_fences(body, false)) {
        return None;
    }
    // Pieces with the most code-like lines first, then the largest.
    let mut ranked: Vec<(usize, usize, Vec<&str>)> = split_at_fence_markers(body)
        .into_iter()
        .map(|piece| {
            let signals = piece.iter().filter(|l| matches_code_pattern(l)).count();
            (signals, non_blank(&piece), piece)
        })
        .filter(|(_, rows, _)| *rows >= MIN_LINES)
        .collect();
    ranked.sort_by_key(|(signals, rows, _)| std::cmp::Reverse((*signals, *rows)));

    let (judged, rest) = ranked.split_at(ranked.len().min(MAX_FENCE_PIECES));
    if let Some(r) = judged.iter().find_map(|(_, _, piece)| detect_code(piece)) {
        return Some(as_code_view(r));
    }
    // The pieces past the bound only get the cheap code scorer. It needs
    // several same-language hits, so a lone keyword-like prose line ("from
    // the archive ...") does not turn a report into code.
    rest.iter()
        .find_map(|(_, _, piece)| score_as_code(piece))
        .map(as_code_view)
}

/// A view whose lines carry line numbers, with the numbers removed.
struct NumberedView<'a> {
    body: Vec<&'a str>,
    starts_at_line_one: bool,
}

impl<'a> NumberedView<'a> {
    fn parse(content: &'a str) -> Option<Self> {
        let mut body = Vec::new();
        let mut rows = 0usize;
        let mut numbered = 0usize;
        let mut starts_at_line_one = false;
        let mut lines: Vec<&str> = LINE_BREAK.split(content).collect();
        // A final line break ends the last line; it does not start another.
        if lines.last().is_some_and(|last| last.is_empty()) {
            lines.pop();
        }
        for (i, line) in lines.iter().copied().enumerate() {
            if line.trim().is_empty() {
                // Plain `nl` leaves blank lines unnumbered; keep them
                // (uncounted) so Markdown structure such as "heading, blank
                // line" survives.
                body.push("");
                continue;
            }
            // Grep's `--` between `-C` groups is not output from the source;
            // count it only when it does not sit between numbered grep rows.
            if is_grep_group_separator(&lines, i) {
                continue;
            }
            rows += 1;
            let Some(caps) = VIEW_PREFIX.captures(line) else {
                continue;
            };
            if numbered == 0 {
                starts_at_line_one = is_one(&caps[1]);
            }
            numbered += 1;
            body.push(&line[caps[0].len()..]);
        }
        let is_view = rows >= MIN_LINES && numbered as f64 >= MIN_NUMBERED_FRACTION * rows as f64;
        is_view.then_some(Self {
            body,
            starts_at_line_one,
        })
    }
}

/// Whether `line` is a numbered row in grep's `-n` format (`12:match`,
/// `12-context`, optionally with a file path) rather than Read's arrow or
/// `cat -n`/`nl`'s tab.
fn is_numbered_grep_row(line: &str) -> bool {
    VIEW_PREFIX
        .captures(line)
        .is_some_and(|caps| matches!(&caps[2], ":" | "-"))
}

/// A standalone `--` only counts as a grep group separator when numbered
/// grep rows sit directly on both sides. A `--` at a boundary or between prose
/// or other numbered views is ordinary output and still counts as a row.
fn is_grep_group_separator(lines: &[&str], index: usize) -> bool {
    if lines[index].trim() != "--" {
        return false;
    }
    let Some(before) = index.checked_sub(1).and_then(|i| lines.get(i)) else {
        return false;
    };
    let Some(after) = lines.get(index + 1) else {
        return false;
    };
    is_numbered_grep_row(before) && is_numbered_grep_row(after)
}

/// Whether a run of decimal digits, in any script, is the number 1. Compared
/// digit by digit, since the run can be too long for an integer.
fn is_one(digits: &str) -> bool {
    let mut significant = digits.chars().map(decimal_value).skip_while(|&d| d == 0);
    significant.next() == Some(1) && significant.next().is_none()
}

/// The value of a character that `\d` matches. Unicode encodes every set of
/// decimal digits as a contiguous 0 to 9 run, so the distance to the start
/// of the run, modulo 10 for adjoining sets, is the value.
fn decimal_value(c: char) -> u32 {
    if let Some(d) = c.to_digit(10) {
        return d;
    }
    let is_digit = |c: char| DIGIT.is_match(c.encode_utf8(&mut [0; 4]));
    let before = (1..c as u32)
        .take_while(|back| char::from_u32(c as u32 - back).is_some_and(is_digit))
        .count();
    before as u32 % 10
}

/// Lines of a view that lie outside fenced examples.
///
/// Fences pair as in CommonMark: a closer is a bare run of the opener's
/// marker, at least as long. A block still open at the end runs to the end.
/// With `first_bare_fence_closes`, a bare first fence is read as the closer
/// of a block begun above the view, dropping the lines before it.
fn outside_fences<'a>(lines: &[&'a str], first_bare_fence_closes: bool) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut opener: Option<&str> = None;
    let mut seen_fence = false;
    for &line in lines {
        let Some(caps) = FENCE.captures(line) else {
            if opener.is_none() {
                out.push(line);
            }
            continue;
        };
        let run = caps.get(1).map_or("", |m| m.as_str());
        let bare = caps[2].is_empty();
        match opener {
            Some(open) => {
                // Runs are one repeated character: a prefix match means the
                // same marker, at least as long.
                if bare && run.starts_with(open) {
                    opener = None;
                }
            }
            None if bare && !seen_fence && first_bare_fence_closes => out.clear(),
            None => opener = Some(run),
        }
        seen_fence = true;
    }
    out
}

/// Whether a fence marker follows other text on a line, as in a string
/// literal or a comment in source; Markdown never puts its fences there.
fn has_inline_fence(lines: &[&str]) -> bool {
    lines.iter().any(|line| {
        FENCE_ANYWHERE.find(line).is_some_and(|m| {
            !line[..m.start()]
                .trim_matches(|c| FENCE_CONTAINER_CHARS.contains(c))
                .is_empty()
        })
    })
}

/// The runs of lines between lines that contain a fence marker anywhere.
fn split_at_fence_markers<'a>(lines: &[&'a str]) -> Vec<Vec<&'a str>> {
    lines
        .split(|line| FENCE_ANYWHERE.is_match(line))
        .map(<[&str]>::to_vec)
        .collect()
}

/// A `# Heading` at column 0 followed by a blank line, as Markdown writes
/// it. Code comments at column 0 are followed by the code they describe.
fn has_markdown_heading(lines: &[&str]) -> bool {
    lines
        .windows(2)
        .any(|w| MARKDOWN_HEADING.is_match(w[0]) && w[1].trim().is_empty())
}

fn non_blank(lines: &[&str]) -> usize {
    lines.iter().filter(|l| !l.trim().is_empty()).count()
}

/// `lines` as shown, then without blank rows. The detector samples a fixed
/// number of rows and scores code hits against the non-blank ones, so blank
/// rows can either crowd code out of the sample or keep the score above its
/// cutoff. Either probe finding code is enough.
fn probes(lines: &[&str]) -> [String; 2] {
    let compact: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| !l.trim().is_empty())
        .collect();
    [lines.join("\n"), compact.join("\n")]
}

fn detect_code(lines: &[&str]) -> Option<DetectionResult> {
    probes(lines)
        .iter()
        .map(|probe| detect_content_type(probe))
        .find(|r| r.content_type == ContentType::SourceCode)
}

/// The regex code scorer alone, without the rest of the detector chain.
fn score_as_code(lines: &[&str]) -> Option<DetectionResult> {
    probes(lines)
        .iter()
        .filter_map(|probe| try_detect_code(probe))
        .find(|r| r.confidence >= CODE_MIN_CONFIDENCE)
}

fn as_code_view(mut body: DetectionResult) -> DetectionResult {
    body.confidence = body.confidence.max(0.8);
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_one_is_recognised_in_any_script_and_length() {
        for one in ["1", "0001", "١", "٠١", "𝟏", "𝟙"] {
            assert!(is_one(one), "{one}");
        }
        for other in ["0", "2", "10", "11", "٢", "١٠", "𝟚", &"1".repeat(5000)] {
            assert!(!is_one(other), "{other}");
        }
    }

    #[test]
    fn a_verdict_other_than_plain_text_is_kept() {
        let grep: String = (1..20)
            .map(|n| format!("src/loader.py:{n}:def step_{n}(self):\n"))
            .collect();
        assert_eq!(
            detect_routing_content_type(&grep).content_type,
            ContentType::SearchResults
        );
    }

    #[test]
    fn too_few_or_mostly_unnumbered_lines_are_not_a_view() {
        assert!(NumberedView::parse("1\timport os\n2\timport sys\n").is_none());
        assert!(NumberedView::parse("1\ta\n2\tb\n3\tc\nplain\nplain\n").is_none());
        assert!(NumberedView::parse("1\ta\n2\tb\n3\tc\n4\td\nplain\n").is_some());
    }

    #[test]
    fn grep_group_separators_do_not_count_as_rows() {
        let view = NumberedView::parse("1:import os\n--\n2:import sys\n3:return 0\n")
            .expect("separators are excluded from the row count");
        assert_eq!(view.body, vec!["import os", "import sys", "return 0"]);
        assert!(view.starts_at_line_one);
    }

    #[test]
    fn separators_outside_numbered_grep_rows_still_count() {
        // Boundary separators, unrelated text, and non-grep numbered rows are
        // ordinary rows, so these 3 numbered rows out of 4 stay below 80%.
        for text in [
            "--\n1:import os\n2:import sys\n3:return 0\n",
            "1:import os\n2:import sys\n3:return 0\n--\n",
            "1:import os\n2:import sys\n-- comment\n3:return 0\n",
            "1→import os\n2→import sys\n--\n3→return 0\n",
            "1\timport os\n2\timport sys\n--\n3\treturn 0\n",
            "plain\n--\n1:import os\n2:import sys\n3:return 0\n",
        ] {
            assert!(NumberedView::parse(text).is_none(), "{text:?}");
        }
    }
}
