//! `SearchHeading` — fold grep/ripgrep `path:line:content` rows under
//! their file or directory, exactly reversibly.
//!
//! Two folds, each with an exact inverse; the smaller one that round-trips
//! wins:
//!
//! - **File heading** (ripgrep `--heading` form): consecutive rows sharing
//!   a path print the path once, then `line:content` rows.
//! - **Directory heading**: consecutive rows sharing a parent directory
//!   print the directory once (ending in `/`), then `base:line:content`
//!   rows — the `grep -rn` case where each file has one match. A `\`
//!   separator variant is tried too when the text holds one (Windows tool
//!   output).
//!
//! Rows that do not parse, and timestamped log lines that merely look
//! like `path:line:content` (`2026-09-02 14:30:00 …`), pass through.
//! The file heading is not offered when it would cut a clock behind a
//! prefix at its hour (`git blame`'s `2026-07-02 19` + `04:14 …`);
//! Python's `search_heading(clocks=True)` keeps such a clock whole.
//! Every fold is decoded again and compared with the input byte for byte
//! before it is returned.
//!
//! Byte-identical (for ASCII line numbers and whitespace) to Python's `lossless_compaction.search_heading` /
//! `search_dir_heading` and their inverses. The timestamp guard follows
//! Python's `_TIMESTAMP_ROW_RE` shape for shape (hand-written: the
//! pipeline layer uses no regex), so both sides decline the same lines.

use super::text_lines::{join_lines, split_lines};
use crate::transforms::pipeline::traits::{ReformatOutput, ReformatTransform, TransformError};
use crate::transforms::ContentType;

const NAME: &str = "search_heading";

/// See the module docs.
#[derive(Debug, Default, Clone, Copy)]
pub struct SearchHeading;

impl SearchHeading {
    /// The smallest fold that decodes back to `text`, or `None` when no
    /// fold is both exact and shorter. The text does not say which fold
    /// made it, so a fold is kept only when every inverse reads it the
    /// same way: back to `text`, or as text it does not apply to.
    pub fn fold(&self, text: &str) -> Option<String> {
        let mut candidates = vec![
            (search_heading(text), search_unheading as fn(&str) -> String),
            (search_dir_heading(text, false), |t: &str| {
                search_dir_unheading(t, false)
            }),
        ];
        if cuts_a_clock(text) {
            candidates.remove(0);
        }
        if text.contains('\\') {
            candidates.push((search_dir_heading(text, true), |t: &str| {
                search_dir_unheading(t, true)
            }));
        }
        let inverses: Vec<fn(&str) -> String> = vec![
            search_unheading,
            |t: &str| search_dir_unheading(t, false),
            |t: &str| search_dir_unheading(t, true),
        ];
        let unambiguous = |folded: &str| {
            inverses.iter().all(|inverse| {
                let read = inverse(folded);
                read == text || read == folded
            })
        };
        candidates
            .into_iter()
            .filter(|(folded, inverse)| {
                folded.len() < text.len() && inverse(folded) == text && unambiguous(folded)
            })
            .map(|(folded, _)| folded)
            .min_by_key(String::len)
    }
}

impl ReformatTransform for SearchHeading {
    fn name(&self) -> &'static str {
        NAME
    }

    fn applies_to(&self) -> &[ContentType] {
        &[ContentType::SearchResults]
    }

    fn apply(&self, content: &str) -> Result<ReformatOutput, TransformError> {
        match self.fold(content) {
            Some(out) => Ok(ReformatOutput::from_lengths(content.len(), out)),
            None => Err(TransformError::skipped(
                NAME,
                "no exact, shorter heading fold",
            )),
        }
    }
}

/// A `path:line:content` row: `path` holds no `:`, `line` is ASCII digits.
struct GrepRow<'a> {
    path: &'a str,
    rest: &'a str,
}

fn grep_row(line: &str) -> Option<GrepRow<'_>> {
    if timestamp_row(line) {
        return None;
    }
    let (path, rest) = line.split_once(':')?;
    (!path.is_empty() && heading_row(rest)).then_some(GrepRow { path, rest })
}

/// A `line:content` row.
fn heading_row(line: &str) -> bool {
    line.split_once(':')
        .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// A `base:line:content` row whose base holds no `/` or `:`.
fn dir_data_row(line: &str) -> bool {
    line.split_once(':')
        .is_some_and(|(base, rest)| !base.is_empty() && !base.contains('/') && heading_row(rest))
}

/// Python `_TIMESTAMP_ROW_RE`, hand-written: after optional whitespace and
/// one optional `[`, any of the timestamp shapes below. Python's `\d` is
/// approximated by `char::is_numeric` (a superset, so Rust declines at
/// least the lines Python declines).
fn timestamp_row(line: &str) -> bool {
    let rest = line.trim_start();
    let rest = rest.strip_prefix('[').unwrap_or(rest);
    let shapes: [fn(&mut Cursor) -> bool; 8] = [
        // 2026-09-02 14:30 / 2026-09-02T14:30
        |c| c.digits(4, 4) && c.lit('-') && c.digits(2, 2) && c.lit('-') && c.clock_tail(),
        // 2026/09/02 14:30
        |c| c.digits(4, 4) && c.lit('/') && c.digits(2, 2) && c.lit('/') && c.clock_tail(),
        // 09/02/2026 14:30
        |c| {
            c.digits(2, 2)
                && c.lit('/')
                && c.digits(2, 2)
                && c.lit('/')
                && c.digits(2, 4)
                && c.one(|ch| ch == ' ' || ch == 'T')
                && c.digits(1, 2)
                && c.lit(':')
                && c.digits(2, 2)
        },
        // syslog: Aug 16 11:02
        |c| {
            c.one(|ch| ch.is_ascii_uppercase())
                && c.run(|ch| ch.is_ascii_lowercase(), 2, 2)
                && c.spaces()
                && c.digits(1, 2)
                && c.spaces()
                && c.digits(1, 2)
                && c.lit(':')
                && c.digits(2, 2)
        },
        // klog: E0902 14:30
        |c| {
            c.one(|ch| matches!(ch, 'I' | 'W' | 'E' | 'F'))
                && c.digits(4, 4)
                && c.spaces()
                && c.digits(1, 2)
                && c.lit(':')
                && c.digits(2, 2)
        },
        // Ruby Logger: I, [2026-09-02T14:30
        |c| {
            c.one(|ch| matches!(ch, 'D' | 'I' | 'W' | 'E' | 'F' | 'A'))
                && c.lit(',')
                && c.lit(' ')
                && c.lit('[')
                && c.digits(4, 4)
                && c.lit('-')
                && c.digits(2, 2)
                && c.lit('-')
                && c.digits(2, 2)
                && c.lit('T')
                && c.digits(2, 2)
                && c.lit(':')
                && c.digits(2, 2)
        },
        // access log: 10.0.0.7 - - [02/Sep/2026:14:30:00
        |c| {
            let field = |ch: char| !ch.is_whitespace() && ch != ':';
            c.run(
                |ch| ch.is_alphanumeric() || matches!(ch, '_' | '.' | '-'),
                1,
                255,
            ) && c.lit(' ')
                && c.run(field, 1, usize::MAX)
                && c.lit(' ')
                && c.run(field, 1, usize::MAX)
                && c.lit(' ')
                && c.lit('[')
                && c.digits(2, 2)
                && c.lit('/')
                && c.one(|ch| ch.is_ascii_uppercase())
                && c.run(|ch| ch.is_ascii_lowercase(), 2, 2)
                && c.lit('/')
                && c.digits(4, 4)
                && c.lit(':')
                && c.digits(2, 2)
                && c.lit(':')
                && c.digits(2, 2)
        },
        // bare 15:03:53 / 15:03:53.123 followed by space, `]` or the end
        |c| {
            c.digits(1, 2) && c.lit(':') && c.digits(2, 2) && c.lit(':') && c.digits(2, 2) && {
                let save = c.0;
                if !(c.one(|ch| ch == '.' || ch == ',') && c.digits(1, usize::MAX)) {
                    c.0 = save;
                }
                c.0.is_empty() || c.one(|ch| ch.is_whitespace() || ch == ']')
            }
        },
    ];
    shapes.iter().any(|shape| shape(&mut Cursor(rest)))
}

/// Whether the file heading would cut some row inside a clock: the path
/// ends in the hour of an `H:MM:SS` clock (no digit after it) that follows
/// an opener, as Python's `_CLOCK_HEADING_RE` defines it: an ISO date and
/// ` ` or `T`, `, YYYY `, `| `, `[`, `=` or `"`.
fn cuts_a_clock(text: &str) -> bool {
    split_lines(text).0.into_iter().any(|line| {
        let Some(row) = grep_row(line) else {
            return false;
        };
        let hour = row
            .path
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .len();
        hour < row.path.len() && clock_at(&line[hour..]) && opens_a_clock(&line[..hour])
    })
}

/// `\d{1,2}:[0-5]\d:[0-5]\d` not followed by another digit.
fn clock_at(rest: &str) -> bool {
    let b = rest.as_bytes();
    let h = b.iter().take(2).take_while(|c| c.is_ascii_digit()).count();
    let pair = |i: usize| {
        b.get(i) == Some(&b':')
            && b.get(i + 1).is_some_and(|c| (b'0'..=b'5').contains(c))
            && b.get(i + 2).is_some_and(u8::is_ascii_digit)
    };
    h > 0 && pair(h) && pair(h + 3) && !b.get(h + 6).is_some_and(u8::is_ascii_digit)
}

/// Whether `prefix` ends in a clock opener (see [`cuts_a_clock`]).
fn opens_a_clock(prefix: &str) -> bool {
    let b = prefix.as_bytes();
    let n = b.len();
    let digits = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_digit);
    let iso_date = n >= 11
        && matches!(b[n - 1], b' ' | b'T')
        && digits(n - 11..n - 7)
        && b[n - 7] == b'-'
        && digits(n - 6..n - 4)
        && b[n - 4] == b'-'
        && digits(n - 3..n - 1);
    let year = n >= 7 && b[n - 7..n - 5] == *b", " && digits(n - 5..n - 1) && b[n - 1] == b' ';
    iso_date || year || prefix.ends_with("| ") || matches!(b.last(), Some(b'[' | b'=' | b'"'))
}

/// A forward-only matcher over the rest of a line. Every repetition in
/// the timestamp shapes is followed by a character outside its own
/// class, so greedy matching never needs to backtrack.
struct Cursor<'a>(&'a str);

impl Cursor<'_> {
    fn run(&mut self, pred: impl Fn(char) -> bool, min: usize, max: usize) -> bool {
        let mut n = 0;
        let mut end = 0;
        for (i, ch) in self.0.char_indices() {
            if n == max || !pred(ch) {
                break;
            }
            n += 1;
            end = i + ch.len_utf8();
        }
        if n < min {
            return false;
        }
        self.0 = &self.0[end..];
        true
    }

    fn one(&mut self, pred: impl Fn(char) -> bool) -> bool {
        self.run(pred, 1, 1)
    }

    fn lit(&mut self, want: char) -> bool {
        self.one(|ch| ch == want)
    }

    fn digits(&mut self, min: usize, max: usize) -> bool {
        self.run(char::is_numeric, min, max)
    }

    fn spaces(&mut self) -> bool {
        self.run(char::is_whitespace, 1, usize::MAX)
    }

    /// `-DD[ T]H:MM` after a `YYYY-MM` prefix: the day, separator and clock.
    fn clock_tail(&mut self) -> bool {
        self.digits(2, 2)
            && self.one(|ch| ch == ' ' || ch == 'T')
            && self.digits(1, 2)
            && self.lit(':')
            && self.digits(2, 2)
    }
}

/// File-heading fold.
pub fn search_heading(text: &str) -> String {
    let (lines, trailing) = split_lines(text);
    let mut out: Vec<&str> = Vec::with_capacity(lines.len());
    let mut current: Option<&str> = None;
    for line in lines {
        match grep_row(line) {
            Some(row) => {
                if current != Some(row.path) {
                    out.push(row.path);
                    current = Some(row.path);
                }
                out.push(row.rest);
            }
            None => {
                out.push(line);
                current = None;
            }
        }
    }
    join_lines(&out, trailing)
}

/// Exact inverse of [`search_heading`]: a header is a non-data line
/// followed by a `line:content` row; it prefixes each data row after it.
pub fn search_unheading(text: &str) -> String {
    let (lines, trailing) = split_lines(text);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut current: Option<&str> = None;
    for (i, &line) in lines.iter().enumerate() {
        let data = heading_row(line);
        if let (Some(path), true) = (current, data) {
            out.push(format!("{path}:{line}"));
            continue;
        }
        if !data && lines.get(i + 1).is_some_and(|next| heading_row(next)) {
            current = Some(line);
            continue;
        }
        current = None;
        out.push(line.to_string());
    }
    join_lines(&out, trailing)
}

/// Directory-heading fold. With `backslash`, `\` also ends a directory.
pub fn search_dir_heading(text: &str, backslash: bool) -> String {
    let (lines, trailing) = split_lines(text);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut current: Option<&str> = None;
    for line in lines {
        let split = grep_row(line).and_then(|row| {
            let cut = row.path.rfind(|c| c == '/' || (backslash && c == '\\'))? + 1;
            Some((&row.path[..cut], &line[cut..]))
        });
        match split {
            Some((dir, rest)) => {
                if current != Some(dir) {
                    out.push(dir.to_string());
                    current = Some(dir);
                }
                out.push(rest.to_string());
            }
            None => {
                out.push(line.to_string());
                current = None;
            }
        }
    }
    join_lines(&out, trailing)
}

/// Exact inverse of [`search_dir_heading`] (same `backslash` flag).
pub fn search_dir_unheading(text: &str, backslash: bool) -> String {
    let (lines, trailing) = split_lines(text);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut current: Option<&str> = None;
    for (i, &line) in lines.iter().enumerate() {
        let data = dir_data_row(line);
        if let (Some(dir), true) = (current, data) {
            out.push(format!("{dir}{line}"));
            continue;
        }
        let header = line.ends_with('/') || (backslash && line.ends_with('\\'));
        if header && lines.get(i + 1).is_some_and(|next| dir_data_row(next)) {
            current = Some(line);
            continue;
        }
        current = None;
        out.push(line.to_string());
    }
    join_lines(&out, trailing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_heading_folds_repeated_paths() {
        let text = "src/a.rs:3:use std::fs;\nsrc/a.rs:9:fn main() {}\nsrc/b.rs:5:use std::io;\n";
        assert_eq!(
            search_heading(text),
            "src/a.rs\n3:use std::fs;\n9:fn main() {}\nsrc/b.rs\n5:use std::io;\n"
        );
        assert_eq!(search_unheading(&search_heading(text)), text);
    }

    #[test]
    fn dir_heading_folds_one_hit_per_file() {
        let text = "src/x/a.rs:1:a\nsrc/x/b.rs:2:b\nsrc/x/c.rs:3:c\n";
        let folded = search_dir_heading(text, false);
        assert_eq!(folded, "src/x/\na.rs:1:a\nb.rs:2:b\nc.rs:3:c\n");
        assert_eq!(search_dir_unheading(&folded, false), text);
        assert_eq!(SearchHeading.fold(text).as_deref(), Some(folded.as_str()));
    }

    #[test]
    fn timestamped_log_lines_are_not_grep_rows() {
        let text = "2026-09-02 14:30:00 [FATAL] a\n2026-09-02 14:31:00 [FATAL] b\n";
        assert_eq!(search_heading(text), text);
        assert_eq!(SearchHeading.fold(text), None);
    }

    #[test]
    fn stray_lines_pass_through_and_end_the_group() {
        let text = "a.rs:1:x\na.rs:2:y\nBinary file b matches\na.rs:3:z\n";
        let folded = SearchHeading.fold(text).unwrap();
        assert_eq!(search_unheading(&folded), text);
    }

    #[test]
    fn an_ambiguous_fold_is_declined() {
        // `12:00` after a header-looking line would decode as a data row.
        // Folded, `note` would read back as the path of `12:00 lunch`.
        let text = "x:1:a\nx:2:b\nnote\n12:00 lunch\n";
        assert_ne!(search_unheading(&search_heading(text)), text);
        assert_eq!(SearchHeading.fold(text), None);
    }

    #[test]
    fn a_clock_behind_a_prefix_is_not_cut_at_its_hour() {
        let blame = "c75 (Dev One 2026-07-02 19:04:14 -0700 1) a\n\
                     c75 (Dev One 2026-07-02 19:04:14 -0700 2) b\n";
        assert_eq!(SearchHeading.fold(blame), None);
        for row in [
            "ts=14:10:10 x",
            "w[14:10:10] x",
            "Nov 24, 2026 10:46:15 AM x",
        ] {
            let text = format!("{row}\n{row}\n");
            assert_eq!(SearchHeading.fold(&text), None, "{row}");
        }
        // No opener: `report14` may be a file and `30` its line.
        let text = "report14:30:10 x\nreport14:31:10 y\n";
        assert!(SearchHeading.fold(text).is_some());
    }

    #[test]
    fn a_fold_two_inverses_read_differently_is_declined() {
        // Numeric file names: the directory fold `d/` over `1:2:x` rows
        // also reads as a file heading `d/` over `line:content` rows.
        let text = "d/1:2:x\nd/3:4:y\nd/5:6:z\n";
        let dir = search_dir_heading(text, false);
        assert_eq!(search_dir_unheading(&dir, false), text);
        assert_ne!(search_unheading(&dir), text);
        assert_ne!(SearchHeading.fold(text).as_deref(), Some(dir.as_str()));
        if let Some(folded) = SearchHeading.fold(text) {
            assert_eq!(search_unheading(&folded), text);
            assert_eq!(search_dir_unheading(&folded, false), text);
        }
    }

    #[test]
    fn backslash_paths_fold_by_directory() {
        let text = "src\\x\\a.rs:1:a\nsrc\\x\\b.rs:2:b\nsrc\\x\\c.rs:3:c\n";
        let folded = SearchHeading.fold(text).unwrap();
        assert_eq!(folded, "src\\x\\\na.rs:1:a\nb.rs:2:b\nc.rs:3:c\n");
    }
}
