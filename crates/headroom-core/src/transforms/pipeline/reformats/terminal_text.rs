//! `TerminalText` — drop what a terminal never shows.
//!
//! Tool output captured from a TTY carries presentation bytes the model
//! pays for and cannot see on a real terminal: colour (SGR), window-title
//! OSC strings, cursor-visibility toggles, and progress bars that redraw
//! the same line with `\r` hundreds of times. This reformat removes them.
//!
//! # Contract: the terminal-visible text is identical
//!
//! The output is exactly the text a terminal would display for the
//! input, line by line. That is a normalisation, not a byte-exact
//! inverse: colour and redraw history are gone. Anything whose visible
//! effect is not fully modelled here makes the whole input pass through
//! unchanged instead of being guessed at:
//!
//! - Removed (invisible): SGR `ESC[…m`, OSC strings whose payload is
//!   never printed (`ESC]0;title BEL`, see `INVISIBLE_OSC`), cursor show/hide and bracketed-paste
//!   mode toggles (`ESC[?25l`, `ESC[?2004h`), `ESC(B`.
//! - Emulated on a one-line screen: `\r` (cursor to column 0), backspace,
//!   and erase-in-line `ESC[K` / `ESC[1K` / `ESC[2K`. The visible line is
//!   what remains after every overwrite: `10%\r50%\r100%` → `100%`. A
//!   bare `\r` counts as a redraw only when the text it overwrites has the
//!   same shape (see `redraws_only`); `alpha record\rbeta record!` may be
//!   records separated by `\r`, so that line declines.
//! - Declined (input returned unchanged): cursor movement, erase-display,
//!   alternate screen, other private modes, every other OSC (OSC 8
//!   hyperlinks carry a target that is information, Kitty's OSC 66 prints
//!   its text), other charsets, NUL, a bare BEL, DEL (data separators in
//!   `-z` / `-print0` output), vertical
//!   tab / form feed, and any unterminated escape. A line that needs
//!   overwrite emulation is also declined if it holds a tab or a non-ASCII
//!   character, whose column widths this module does not model — except
//!   for what precedes a `\r` + erase-line, which can never show.
//!
//! A `\r` immediately before `\n` (or at the end of the text) is a CRLF
//! line ending, not a redraw: it is kept byte-for-byte, so CRLF output
//! (HTTP headers, Windows files) is untouched.
//!
//! # Known limits
//!
//! The screen is taken as unbounded in width: captured tool output has no
//! terminal width, so `\r` and erase act on the whole logical line, not
//! on its last wrapped row. Text written under SGR 8 (conceal) is kept,
//! although a terminal hides it: that leaks text, it never loses it.
//!
//! The contract is about what a terminal shows. Output where the escape
//! bytes themselves are the subject (an agent testing its own colour
//! output, a file that embeds a literal ESC) loses them; set
//! `HEADROOM_LOSSLESS_COMPACTION=0` to turn every lossless reformat off.
//!
//! Deterministic, no regex, one pass over the bytes.

use crate::transforms::pipeline::traits::{ReformatOutput, ReformatTransform, TransformError};
use crate::transforms::ContentType;

const NAME: &str = "terminal_text";

const ESC: char = '\x1b';
/// Erase-to-start sequences one line may hold before it is declined.
const MAX_ERASE_TO_START: usize = 64;
const BEL: char = '\x07';

/// See the module docs.
#[derive(Debug, Default, Clone, Copy)]
pub struct TerminalText;

impl TerminalText {
    /// The terminal-visible text of `text`, or `None` when that equals
    /// `text` or the input holds an effect this module does not model.
    pub fn normalize(&self, text: &str) -> Option<String> {
        if !needs_work(text) {
            return None;
        }
        let mut out = String::with_capacity(text.len());
        for (i, line) in text.split('\n').enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let (body, crlf) = match line.strip_suffix('\r') {
                Some(body) => (body, true),
                None => (line, false),
            };
            visible_line(body, &mut out)?;
            if crlf {
                out.push('\r');
            }
        }
        (out != text).then_some(out)
    }
}

impl ReformatTransform for TerminalText {
    fn name(&self) -> &'static str {
        NAME
    }

    fn applies_to(&self) -> &[ContentType] {
        // Terminal output shapes. Not JsonArray (a raw ESC is not valid
        // JSON), and not SourceCode, GitDiff or SearchResults: their lines
        // quote file bytes, where a lone `\r` is content, not a redraw.
        &[
            ContentType::BuildOutput,
            ContentType::PlainText,
            ContentType::Tabular,
        ]
    }

    fn apply(&self, content: &str) -> Result<ReformatOutput, TransformError> {
        match self.normalize(content) {
            Some(out) => Ok(ReformatOutput::from_lengths(content.len(), out)),
            None => Err(TransformError::skipped(
                NAME,
                "no invisible terminal bytes, or an unmodelled effect",
            )),
        }
    }
}

/// Cheap pre-check: an ESC, a control character other than `\t`/`\n`,
/// DEL, or a `\r` that is not a line ending.
fn needs_work(text: &str) -> bool {
    let b = text.as_bytes();
    b.iter().enumerate().any(|(i, &c)| match c {
        b'\r' => !matches!(b.get(i + 1), None | Some(b'\n')),
        b'\t' | b'\n' => false,
        0x7f => true,
        c => c < 0x20,
    })
}

/// One parsed unit of a line.
enum Piece {
    Text(char),
    CarriageReturn,
    Backspace,
    /// Erase-in-line with its mode: 0 = to end, 1 = to start, 2 = whole line.
    Erase(u8),
    Invisible,
}

/// Append the visible form of `line` (no `\n`) to `out`; `None` declines.
fn visible_line(line: &str, out: &mut String) -> Option<()> {
    let pieces = parse(line)?;
    // Nothing before the last "cursor home + line erased" can show, whatever
    // its column widths, so only what follows it is emulated.
    let pieces = &pieces[last_reset(&pieces).map_or(0, |i| i + 1)..];
    let overwrites = pieces.iter().any(|p| {
        matches!(
            p,
            Piece::CarriageReturn | Piece::Backspace | Piece::Erase(_)
        )
    });
    if !overwrites {
        out.extend(pieces.iter().filter_map(|p| match p {
            Piece::Text(c) => Some(*c),
            _ => None,
        }));
        return Some(());
    }
    // Overwrite emulation needs one column per character.
    if pieces
        .iter()
        .any(|p| matches!(p, Piece::Text(c) if !c.is_ascii() || *c == '\t'))
    {
        return None;
    }
    // A bare `\r` is a redraw only when the text it overwrites is the
    // same line drawn again (a progress bar or counter). Otherwise it may
    // separate records (classic Mac line endings, a file read as is), and
    // overwriting them would lose data.
    if !redraws_only(pieces) {
        return None;
    }
    // Each erase-to-start rewrites every cell before the cursor; bound the
    // count per line so one hostile line cannot make this quadratic.
    let erases_to_start = pieces
        .iter()
        .filter(|p| matches!(p, Piece::Erase(1)))
        .count();
    if erases_to_start > MAX_ERASE_TO_START {
        return None;
    }
    // `None` is a cell no character was left in (never written, or erased).
    let mut cells: Vec<Option<char>> = Vec::new();
    let mut cursor = 0usize;
    for p in pieces {
        match *p {
            Piece::Text(c) => {
                if cursor >= cells.len() {
                    cells.resize(cursor + 1, None);
                }
                cells[cursor] = Some(c);
                cursor += 1;
            }
            Piece::CarriageReturn => cursor = 0,
            Piece::Backspace => cursor = cursor.saturating_sub(1),
            Piece::Erase(0) => cells.truncate(cursor),
            Piece::Erase(1) => {
                let end = (cursor + 1).min(cells.len());
                cells[..end].iter_mut().for_each(|c| *c = None);
            }
            Piece::Erase(_) => cells.clear(),
            Piece::Invisible => {}
        }
    }
    while cells.last() == Some(&None) {
        cells.pop();
    }
    out.extend(cells.into_iter().map(|c| c.unwrap_or(' ')));
    Some(())
}

/// Whether every non-empty segment a `\r` overwrites has the shape of the
/// segment drawn over it: once digits and progress-bar or spinner
/// characters (`#=<>-.|/\\*+~_:` and spaces) are collapsed, one shape is
/// a prefix of the other (`  10% fetching x` / `  40% fetching x`,
/// `added 407` / `added 412, done`). Records that differ in their words
/// (`alpha record` / `beta record!`) are not a redraw.
fn redraws_only(pieces: &[Piece]) -> bool {
    let mut segments: Vec<String> = vec![String::new()];
    for p in pieces {
        match p {
            Piece::Text(c) => segments.last_mut().expect("one segment").push(*c),
            Piece::CarriageReturn => segments.push(String::new()),
            _ => {}
        }
    }
    segments
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| shape(s))
        .collect::<Vec<_>>()
        .windows(2)
        .all(|w| w[0].starts_with(&w[1]) || w[1].starts_with(&w[0]))
}

/// `text` with every run of digits and progress characters as one `#`.
fn shape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let progress = c.is_ascii_digit() || "#=<>-.|/\\*+~_: ".contains(c);
        if !progress {
            out.push(c);
        } else if !out.ends_with('#') {
            out.push('#');
        }
    }
    out
}

/// Index of the last piece that leaves the line empty with the cursor at
/// column 0: `\r` then erase-to-end or erase-line, or erase-line then `\r`.
fn last_reset(pieces: &[Piece]) -> Option<usize> {
    let mut prev: Option<&Piece> = None;
    let mut reset = None;
    for (i, p) in pieces.iter().enumerate() {
        if matches!(p, Piece::Invisible) {
            continue;
        }
        let homes_and_clears = matches!(
            (prev, p),
            (Some(Piece::CarriageReturn), Piece::Erase(0 | 2))
                | (Some(Piece::Erase(2)), Piece::CarriageReturn)
        );
        if homes_and_clears {
            reset = Some(i);
        }
        prev = Some(p);
    }
    reset
}

/// Split a line into pieces; `None` on anything unmodelled.
fn parse(line: &str) -> Option<Vec<Piece>> {
    let mut pieces = Vec::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        let piece = match c {
            ESC => escape(&mut chars)?,
            '\r' => Piece::CarriageReturn,
            '\x08' => Piece::Backspace,
            '\t' => Piece::Text(c),
            // NUL, a bare BEL and DEL print nothing, but they can be data:
            // `git ls-files -z` / `find -print0` separate names with NUL.
            // Dropping them would merge the names, so the line declines,
            // as for every other control character.
            c if (c as u32) < 0x20 || c == '\x7f' => return None,
            c => Piece::Text(c),
        };
        pieces.push(piece);
    }
    Some(pieces)
}

/// Parse the escape sequence after an ESC.
fn escape(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<Piece> {
    match chars.next()? {
        '[' => csi(chars),
        ']' => osc(chars),
        '(' => (chars.next()? == 'B').then_some(Piece::Invisible),
        _ => None,
    }
}

/// CSI: parameter bytes 0x30–0x3F, intermediates 0x20–0x2F, one final byte.
fn csi(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<Piece> {
    let mut params = String::new();
    while let Some(&c) = chars.peek() {
        if !('\x30'..='\x3f').contains(&c) {
            break;
        }
        params.push(c);
        chars.next();
    }
    let mut intermediates = false;
    while let Some(&c) = chars.peek() {
        if !('\x20'..='\x2f').contains(&c) {
            break;
        }
        intermediates = true;
        chars.next();
    }
    let fin = chars.next()?;
    if intermediates {
        return None;
    }
    match fin {
        'm' => Some(Piece::Invisible),
        'K' => match params.as_str() {
            "" | "0" => Some(Piece::Erase(0)),
            "1" => Some(Piece::Erase(1)),
            "2" => Some(Piece::Erase(2)),
            _ => None,
        },
        'h' | 'l' => matches!(params.as_str(), "?25" | "?2004").then_some(Piece::Invisible),
        _ => None,
    }
}

/// OSC: up to BEL or ST (`ESC \`). Only the codes in [`INVISIBLE_OSC`]
/// are removed; any other declines.
fn osc(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<Piece> {
    let mut body = String::new();
    loop {
        match chars.next()? {
            BEL => break,
            ESC if chars.next()? == '\\' => break,
            ESC => return None,
            c => body.push(c),
        }
    }
    let code = body.split(';').next().unwrap_or("");
    INVISIBLE_OSC.contains(&code).then_some(Piece::Invisible)
}

/// OSC codes whose payload a terminal never prints: titles (0-2), colour
/// set and query (4, 10-12, 104, 110-112), working directory (7),
/// notifications (9), clipboard (52) and shell-integration marks (133,
/// 633). Any other code may print text (a hyperlink's label after OSC 8,
/// Kitty's OSC 66 text sizing, iTerm2's inline images), so it declines.
const INVISIBLE_OSC: [&str; 16] = [
    "0", "1", "2", "4", "7", "9", "10", "11", "12", "52", "104", "110", "111", "112", "133", "633",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(s: &str) -> Option<String> {
        TerminalText.normalize(s)
    }

    #[test]
    fn plain_text_is_left_alone() {
        assert_eq!(norm("hello\nworld\n"), None);
        assert_eq!(norm("a\tb\n"), None);
    }

    #[test]
    fn crlf_line_endings_are_kept_byte_for_byte() {
        assert_eq!(norm("HTTP/1.1 200 OK\r\nServer: x\r\n\r\n"), None);
        assert_eq!(norm("trailing\r"), None);
    }

    #[test]
    fn an_osc_that_may_print_text_declines() {
        assert_eq!(norm("\x1b]0;title\x07ok\n").as_deref(), Some("ok\n"));
        assert_eq!(norm("\x1b]66;s=2;Big\x07 ok\n"), None);
        assert_eq!(norm("\x1b]8;;https://x\x07x\x1b]8;;\x07\n"), None);
    }

    #[test]
    fn nul_separated_names_are_left_alone() {
        assert_eq!(norm("README.md\0Cargo.toml\0Cargo.lock\0"), None);
        assert_eq!(norm("\x1b[31ma\x1b[0m\0b\n"), None);
        assert_eq!(norm("ding\x07\n"), None);
        assert_eq!(norm("\x1b[1ma\x1b[0m\x7fb\n"), None);
    }

    #[test]
    fn sgr_colour_is_removed() {
        assert_eq!(
            norm("\x1b[31merror\x1b[0m: bad\n").as_deref(),
            Some("error: bad\n")
        );
    }

    #[test]
    fn progress_redraw_keeps_the_final_frame() {
        assert_eq!(
            norm("10%\r50%\r100%\ndone\n").as_deref(),
            Some("100%\ndone\n")
        );
    }

    #[test]
    fn a_shorter_redraw_leaves_the_tail_a_terminal_would_show() {
        assert_eq!(norm("50%\r7").as_deref(), Some("70%"));
    }

    #[test]
    fn cr_separated_records_are_not_a_redraw() {
        assert_eq!(norm("alpha record\rbeta record!\rfinal record!\n"), None);
        assert_eq!(norm("abc\rX"), None);
    }

    #[test]
    fn erase_before_redraw_shows_only_the_redraw() {
        assert_eq!(
            norm("Downloading 100 files...\x1b[2K\rDone\n").as_deref(),
            Some("Done\n")
        );
        assert_eq!(norm("50%\r1\x1b[K\n").as_deref(), Some("1\n"));
    }

    #[test]
    fn redraw_then_crlf_keeps_the_crlf() {
        assert_eq!(norm("1/3\r3/3\r\n").as_deref(), Some("3/3\r\n"));
    }

    #[test]
    fn backspace_overwrites() {
        assert_eq!(norm("ab\x08c").as_deref(), Some("ac"));
    }

    #[test]
    fn cursor_visibility_and_titles_are_invisible() {
        assert_eq!(
            norm("\x1b[?25l\x1b]0;title\x07ok\x1b[?25h").as_deref(),
            Some("ok")
        );
    }

    #[test]
    fn unmodelled_effects_decline_the_whole_input() {
        // cursor up
        assert_eq!(norm("a\n\x1b[1Ab\n"), None);
        // alternate screen
        assert_eq!(norm("\x1b[?1049hx"), None);
        // hyperlink target is information
        assert_eq!(norm("\x1b]8;;https://x\x1b\\x\x1b]8;;\x1b\\"), None);
        // unterminated escape
        assert_eq!(norm("x\x1b["), None);
        // overwrite with a tab or wide character
        assert_eq!(norm("a\tb\rc"), None);
        assert_eq!(norm("日本\rx"), None);
        // more erase-to-start sequences than the per-line bound
        assert_eq!(norm(&"a\x1b[1K".repeat(65)), None);
    }

    #[test]
    fn a_wide_progress_bar_erased_before_each_redraw_keeps_its_last_frame() {
        assert_eq!(
            norm("\x1b[?25l━━ 0%\r\x1b[2K━━━━ 50%\r\x1b[2K━━━━━━ 100%\n\x1b[?25hok\n").as_deref(),
            Some("━━━━━━ 100%\nok\n")
        );
    }

    #[test]
    fn non_ascii_text_without_overwrites_is_fine() {
        assert_eq!(norm("\x1b[1m日本\x1b[0m").as_deref(), Some("日本"));
    }

    #[test]
    fn apply_reports_skip_when_nothing_changes() {
        assert!(matches!(
            TerminalText.apply("plain"),
            Err(TransformError::Skipped { .. })
        ));
        let r = TerminalText.apply("\x1b[1mx\x1b[0m").unwrap();
        assert_eq!(r.output, "x");
        assert_eq!(r.bytes_saved, 8);
    }
}
