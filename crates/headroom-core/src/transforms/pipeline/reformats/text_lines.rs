//! Line splitting that rejoins byte-exactly, shared by the line-based
//! lossless reformats. Mirrors `_split_keep_trailing` / `_join` in
//! Python's `lossless_compaction`.

/// Lines of `text` without their `\n`, plus whether it ended in `\n`.
/// `""` is no lines; `"\n"` is one empty line with a trailing newline.
pub(crate) fn split_lines(text: &str) -> (Vec<&str>, bool) {
    if text.is_empty() {
        return (Vec::new(), false);
    }
    match text.strip_suffix('\n') {
        Some(body) => (body.split('\n').collect(), true),
        None => (text.split('\n').collect(), false),
    }
}

/// Inverse of [`split_lines`].
pub(crate) fn join_lines<S: AsRef<str>>(lines: &[S], trailing: bool) -> String {
    let mut out = String::with_capacity(lines.iter().map(|l| l.as_ref().len() + 1).sum());
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(line.as_ref());
    }
    if trailing {
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_then_join_is_identity() {
        for text in ["", "\n", "a", "a\n", "a\n\nb", "a\nb\n\n"] {
            let (lines, trailing) = split_lines(text);
            assert_eq!(join_lines(&lines, trailing), text, "{text:?}");
        }
    }
}
