//! `TerminalCleanup` — drop the colour codes a terminal never shows.
//!
//! Command output captured from a TTY carries presentation bytes the
//! model pays for and cannot see on a real terminal: colour (SGR),
//! window-title OSC strings and cursor-visibility toggles. This step
//! removes them.
//!
//! # Not a lossless reformat
//!
//! The removed bytes are gone; nothing can restore them. That is fine
//! for a build or test run, where colour carries no information, and
//! wrong for a file read or search hit, where an escape byte may be the
//! content. So this step is never part of the lossless set: callers run
//! it only on the output of a known shell command that is not a read,
//! search or diff, and never in byte-exact mode.
//!
//! # Contract: the terminal-visible text is identical
//!
//! The output is the input with invisible escape sequences removed and
//! every other byte kept in place. Colour is gone; no visible character
//! is moved, merged or overwritten. Anything whose visible effect is not
//! a plain removal makes the whole input pass through unchanged:
//!
//! - Removed (invisible): SGR `ESC[…m`, OSC strings whose payload is
//!   never printed (`ESC]0;title BEL`, see `INVISIBLE_OSC`), cursor
//!   show/hide and bracketed-paste mode toggles (`ESC[?25l`,
//!   `ESC[?2004h`), `ESC(B`.
//! - Declined (input returned unchanged): a bare `\r`, backspace and
//!   erase-in-line (`ESC[K`, `ESC[1K`, `ESC[2K`). These are not emulated
//!   as redraws: a bare `\r` also separates records (classic Mac line
//!   endings, a file read as is), and records of the same shape
//!   (`record 111\rrecord 222`) look exactly like a progress counter, so
//!   collapsing them would lose data with no copy to recover it from.
//! - Also declined: cursor movement, erase-display, alternate screen,
//!   other private modes, every other OSC (OSC 8 hyperlinks carry a
//!   target that is information, Kitty's OSC 66 prints its text), other
//!   charsets, NUL, a bare BEL, DEL (data separators in `-z` / `-print0`
//!   output), vertical tab / form feed, and any unterminated escape.
//!
//! A `\r` immediately before `\n` (or at the end of the text) is a CRLF
//! line ending: it is kept byte-for-byte, so CRLF output (HTTP headers,
//! Windows files) is untouched.
//!
//! # Known limits
//!
//! Text written under SGR 8 (conceal) is kept, although a terminal hides
//! it: that leaks text, it never loses it.
//!
//! The contract is about what a terminal shows. Command output where the
//! escape bytes themselves are the subject (an agent testing its own
//! colour output) loses them; byte-exact mode or
//! `HEADROOM_LOSSLESS_COMPACTION=0` turns this step off.
//!
//! Deterministic, no regex, one pass over the bytes.

use crate::transforms::pipeline::traits::{ReformatOutput, ReformatTransform, TransformError};
use crate::transforms::ContentType;

const NAME: &str = "terminal_cleanup";

const ESC: char = '\x1b';
const BEL: char = '\x07';

/// See the module docs.
#[derive(Debug, Default, Clone, Copy)]
pub struct TerminalCleanup;

impl TerminalCleanup {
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

impl ReformatTransform for TerminalCleanup {
    fn name(&self) -> &'static str {
        NAME
    }

    fn applies_to(&self) -> &[ContentType] {
        // Terminal output shapes. Not JsonArray (a raw ESC is not valid
        // JSON), and not SourceCode, GitDiff or SearchResults: their lines
        // quote file bytes, where an escape sequence is content.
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

/// Append `line` (no `\n`, no CRLF `\r`) to `out` without its invisible
/// escape sequences; `None` declines.
fn visible_line(line: &str, out: &mut String) -> Option<()> {
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ESC => escape(&mut chars)?,
            '\t' => out.push(c),
            // A bare `\r`, backspace, NUL, a bare BEL and DEL are declined:
            // `\r` may separate records, and NUL separates names in
            // `git ls-files -z` / `find -print0`.
            c if (c as u32) < 0x20 || c == '\x7f' => return None,
            c => out.push(c),
        }
    }
    Some(())
}

/// Consume the escape sequence after an ESC: `Some` when it is
/// invisible, `None` when it declines.
fn escape(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<()> {
    match chars.next()? {
        '[' => csi(chars),
        ']' => osc(chars),
        '(' => (chars.next()? == 'B').then_some(()),
        _ => None,
    }
}

/// CSI: parameter bytes 0x30–0x3F, intermediates 0x20–0x2F, one final byte.
fn csi(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<()> {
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
        'm' => Some(()),
        'h' | 'l' => matches!(params.as_str(), "?25" | "?2004").then_some(()),
        _ => None,
    }
}

/// OSC: up to BEL or ST (`ESC \`). Only the codes in [`INVISIBLE_OSC`]
/// are removed; any other declines.
fn osc(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<()> {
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
    INVISIBLE_OSC.contains(&code).then_some(())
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
        TerminalCleanup.normalize(s)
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
    fn a_bare_cr_is_never_a_redraw() {
        assert_eq!(norm("alpha record\rbeta record!\rfinal record!\n"), None);
        assert_eq!(norm("record 111\rrecord 222\rrecord 333\n"), None);
        assert_eq!(norm("10%\r50%\r100%\n"), None);
        // colour elsewhere does not let the CR line through
        assert_eq!(norm("\x1b[1mok\x1b[0m\n10%\r100%\n"), None);
    }

    #[test]
    fn backspace_and_erase_in_line_decline() {
        assert_eq!(norm("ab\x08c\n"), None);
        for erase in ["\x1b[K", "\x1b[0K", "\x1b[1K", "\x1b[2K"] {
            assert_eq!(
                norm(&format!("\x1b[31mx\x1b[0m{erase}done\n")),
                None,
                "{erase:?}"
            );
        }
    }

    #[test]
    fn colour_on_crlf_lines_keeps_the_crlf() {
        assert_eq!(
            norm("\x1b[32mok\x1b[0m\r\nnext\r\n").as_deref(),
            Some("ok\r\nnext\r\n")
        );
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
    }

    #[test]
    fn non_ascii_text_without_overwrites_is_fine() {
        assert_eq!(norm("\x1b[1m日本\x1b[0m").as_deref(), Some("日本"));
    }

    #[test]
    fn apply_reports_skip_when_nothing_changes() {
        assert!(matches!(
            TerminalCleanup.apply("plain"),
            Err(TransformError::Skipped { .. })
        ));
        let r = TerminalCleanup.apply("\x1b[1mx\x1b[0m").unwrap();
        assert_eq!(r.output, "x");
        assert_eq!(r.bytes_saved, 8);
    }
}
