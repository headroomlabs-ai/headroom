//! `PathHeading` — fold a pure file-path listing (`find`, `ls -1`,
//! `rg -l`) by parent directory, exactly reversibly.
//!
//! Each parent directory is printed once on its own line (ending in `/`),
//! then the bare basenames beneath it:
//!
//! ```text
//! ./src/transforms/a.rs        ./src/transforms/
//! ./src/transforms/b.rs   →    a.rs
//! ./src/c.rs                   b.rs
//!                              ./src/
//!                              c.rs
//! ```
//!
//! Only a *pure* listing folds: every non-blank line must be a path row
//! and there must be at least two. Text that merely holds path-shaped
//! lines (template closers like `{{/if}}`, a `N/A` column) passes
//! through. The fold is decoded again and compared byte for byte before
//! it is returned.
//!
//! Byte-identical (for ASCII whitespace) to Python's `lossless_compaction.path_heading` /
//! `path_unheading` (`_PATH_ROW_RE`, hand-written here: an optional `/`,
//! `./` or `../` root, one or more directory segments that each hold a
//! word character, then a basename; no whitespace, `:`, `<`, `>` or `;`).
//!
//! Text known to be a listing ([`PathHeading::fold_listing`]) may also hold
//! rows with no directory under a `./` or `../` root: `find .` prints a
//! top-level file as `./setup.py`. In other text such a row can be a command
//! to run (`./configure`), so [`PathHeading::fold`] does not take it.

use super::text_lines::{join_lines, split_lines};
use crate::transforms::pipeline::traits::{ReformatOutput, ReformatTransform, TransformError};
use crate::transforms::ContentType;

const NAME: &str = "path_heading";

/// See the module docs.
#[derive(Debug, Default, Clone, Copy)]
pub struct PathHeading;

impl PathHeading {
    /// The folded listing, or `None` when `text` is not a pure listing,
    /// the fold does not decode back exactly, or it is not shorter.
    pub fn fold(&self, text: &str) -> Option<String> {
        fold_exact(text, false)
    }

    /// [`fold`](Self::fold) for the output of a command that lists files.
    pub fn fold_listing(&self, text: &str) -> Option<String> {
        fold_exact(text, true)
    }
}

fn fold_exact(text: &str, listing: bool) -> Option<String> {
    let folded = path_heading(text, listing);
    (folded.len() < text.len() && path_unheading(&folded) == text).then_some(folded)
}

impl ReformatTransform for PathHeading {
    fn name(&self) -> &'static str {
        NAME
    }

    fn applies_to(&self) -> &[ContentType] {
        // A listing has no stable detector class of its own; the fold
        // itself refuses anything that is not a pure listing.
        &[ContentType::PlainText, ContentType::SearchResults]
    }

    fn apply(&self, content: &str) -> Result<ReformatOutput, TransformError> {
        match self.fold(content) {
            Some(out) => Ok(ReformatOutput::from_lengths(content.len(), out)),
            None => Err(TransformError::skipped(
                NAME,
                "not a pure path listing that folds",
            )),
        }
    }
}

fn segment_char(c: char) -> bool {
    !(c == '/' || c.is_whitespace() || matches!(c, ':' | '<' | '>' | ';'))
}

fn word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `(dir ending in '/', basename)` when `line` is a path row. In a known
/// `listing`, the directory may be a `./` or `../` root alone.
fn path_row(line: &str, listing: bool) -> Option<(&str, &str)> {
    let cut = line.rfind('/')? + 1;
    let (dir, base) = line.split_at(cut);
    if base.is_empty() || !base.chars().all(segment_char) {
        return None;
    }
    let segments_ok = |body: &str| {
        let body = body.strip_suffix('/').unwrap_or(body);
        !body.is_empty()
            && body
                .split('/')
                .all(|s| !s.is_empty() && s.chars().all(segment_char) && s.chars().any(word_char))
    };
    let roots = ["../", "./", "/", ""];
    let bare_root = listing && matches!(dir, "./" | "../");
    (bare_root
        || roots
            .iter()
            .any(|root| dir.strip_prefix(root).is_some_and(segments_ok)))
    .then_some((dir, base))
}

/// The raw fold; `text` unchanged when it is not a pure listing of ≥ 2 rows.
pub fn path_heading(text: &str, listing: bool) -> String {
    let (lines, trailing) = split_lines(text);
    let mut rows = Vec::with_capacity(lines.len());
    for line in &lines {
        let row = path_row(line, listing);
        if !line.is_empty() && row.is_none() {
            return text.to_string();
        }
        rows.push(row);
    }
    if rows.iter().flatten().count() < 2 {
        return text.to_string();
    }
    let mut out: Vec<&str> = Vec::with_capacity(lines.len() * 2);
    let mut current: Option<&str> = None;
    for (line, row) in lines.iter().zip(rows) {
        match row {
            Some((dir, base)) => {
                if current != Some(dir) {
                    out.push(dir);
                    current = Some(dir);
                }
                out.push(base);
            }
            None => {
                out.push(line);
                current = None;
            }
        }
    }
    join_lines(&out, trailing)
}

/// Exact inverse of [`path_heading`]: a line ending in `/` followed by a
/// basename row (non-empty, no `/`) prefixes each basename row after it.
pub fn path_unheading(text: &str) -> String {
    let (lines, trailing) = split_lines(text);
    let is_base = |l: &str| !l.is_empty() && !l.contains('/');
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut current: Option<&str> = None;
    for (i, &line) in lines.iter().enumerate() {
        if let (Some(dir), true) = (current, is_base(line)) {
            out.push(format!("{dir}{line}"));
            continue;
        }
        if line.ends_with('/') && lines.get(i + 1).is_some_and(|next| is_base(next)) {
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
    fn folds_a_find_listing() {
        let text = "./src/t/a.rs\n./src/t/b.rs\n./src/c.rs\n";
        let folded = PathHeading.fold(text).unwrap();
        assert_eq!(folded, "./src/t/\na.rs\nb.rs\n./src/\nc.rs\n");
        assert_eq!(path_unheading(&folded), text);
    }

    #[test]
    fn a_non_listing_passes_through() {
        assert_eq!(PathHeading.fold("{{/if}}\n{{/each}}\n"), None);
        assert_eq!(PathHeading.fold("src/a.rs\nhello world\n"), None);
        assert_eq!(PathHeading.fold("src/a.rs\n"), None);
    }

    #[test]
    fn parent_relative_paths_are_not_rows() {
        // Python's `_PATH_ROW_RE` gives `..` no word character.
        assert_eq!(path_row("../../x/y", true), None);
        assert_eq!(path_row("../x/y", false), Some(("../x/", "y")));
    }

    #[test]
    fn rows_under_a_dot_root_alone_fold_only_in_a_known_listing() {
        for root in ["./", "../"] {
            let text = format!("{root}prepare\n{root}compile\n{root}check\n");
            assert_eq!(PathHeading.fold(&text), None);
            let folded = PathHeading.fold_listing(&text).unwrap();
            assert_eq!(folded, format!("{root}\nprepare\ncompile\ncheck\n"));
            assert_eq!(path_unheading(&folded), text);
        }
        for row in ["/vmlinuz", "setup.py", "./", "../../x"] {
            assert_eq!(path_row(row, true), None, "{row}");
        }
    }

    #[test]
    fn blank_lines_reset_the_group() {
        let text = "a/x\na/y\n\na/z\na/w\n";
        let folded = PathHeading.fold(text).unwrap();
        assert_eq!(folded, "a/\nx\ny\n\na/\nz\nw\n");
    }
}
