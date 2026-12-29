//! TextCrusher: fast deterministic extractive prose compressor (Phase 2, #1171).
//!
//! Splits prose into sentence segments, scores each by recency + query
//! relevance + structural salience, suppresses near-duplicates via a global
//! word-shingle index, and keeps the top segments (in original order) up to a
//! target ratio. Output is extractive: the kept sentences are verbatim words
//! (each segment trimmed, re-joined with `\n`) -- no invented words, no rewrite.
//!
//! The relevance term REUSES the shared [`BM25Scorer`](crate::relevance) for
//! non-CJK text. CJK has no spaces/ASCII terminators, so CJK-bearing input takes
//! an ICU (UAX#29 + dictionary) sentence/word segmentation path with a local
//! BM25 over the ICU tokens; pure-ASCII text is byte-identical to before.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::LazyLock;

use super::config::TextCrusherConfig;
use crate::relevance::{BM25Scorer, RelevanceScorer};
use icu_segmenter::{
    SentenceSegmenter, SentenceSegmenterBorrowed, WordSegmenter, WordSegmenterBorrowed,
};

// ICU segmenters resolved ONCE and reused (compiled_data is static, so the
// borrowed view is 'static). A fresh segmenter per call would dominate this
// compressor's request-path budget -- compress() tokenizes every segment.
static SENTENCE_SEGMENTER: LazyLock<SentenceSegmenterBorrowed<'static>> =
    LazyLock::new(|| SentenceSegmenter::new(Default::default()));
static WORD_SEGMENTER: LazyLock<WordSegmenterBorrowed<'static>> =
    LazyLock::new(|| WordSegmenter::new_dictionary(Default::default()));

/// True for CJK ideographs, kana, Hangul, plus CJK punctuation (。、「」) and
/// half/full-width forms — scripts/marks without ASCII spaces or terminators,
/// which the default ASCII splitter/tokenizer can't segment. CJK-bearing text
/// takes the ICU path; pure-ASCII text is byte-identical to before.
fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3000..=0x303F        // CJK symbols & punctuation (。、「」【】)
            | 0x3040..=0x30FF  // Hiragana + Katakana
            | 0x3400..=0x4DBF  // CJK Ext A
            | 0x4E00..=0x9FFF  // CJK Unified
            | 0xAC00..=0xD7AF  // Hangul syllables
            | 0xF900..=0xFAFF  // CJK Compatibility ideographs
            | 0xFF00..=0xFFEF  // half/full-width forms (！？ ｶﾅ)
            | 0x20000..=0x2FA1F // CJK Ext B–F + Compat Supplement
    )
}

/// Token count for the reported ratio: ASCII whitespace words for non-CJK
/// (unchanged), CJK-aware tokens when CJK is present. Whitespace-splitting would
/// count a space-free CJK string as ONE token, making compression_ratio nonsense
/// (a newline-joined N-segment output looks like N tokens vs a 1-token input).
fn count_tokens(s: &str) -> usize {
    if s.chars().any(is_cjk) {
        tokens(s).len()
    } else {
        s.split_whitespace().count()
    }
}

const KEYWORDS: [&str; 10] = [
    "error",
    "exception",
    "failed",
    "failure",
    "fail",
    "warning",
    "traceback",
    "assert",
    "todo",
    "fixme",
];

#[derive(Debug, Clone)]
pub struct TextCrusherResult {
    pub compressed: String,
    pub original_tokens: usize,
    pub compressed_tokens: usize,
    pub compression_ratio: f64,
    pub kept_segments: usize,
    pub total_segments: usize,
}

pub struct TextCrusher {
    config: TextCrusherConfig,
    scorer: BM25Scorer,
}

impl Default for TextCrusher {
    fn default() -> Self {
        TextCrusher::new(TextCrusherConfig::default())
    }
}

impl TextCrusher {
    pub fn new(config: TextCrusherConfig) -> Self {
        TextCrusher {
            config,
            scorer: BM25Scorer::default(),
        }
    }

    fn passthrough(content: &str, n_segments: usize) -> TextCrusherResult {
        let toks = count_tokens(content);
        TextCrusherResult {
            compressed: content.to_string(),
            original_tokens: toks,
            compressed_tokens: toks,
            compression_ratio: 1.0,
            kept_segments: n_segments,
            total_segments: n_segments,
        }
    }

    pub fn compress(
        &self,
        content: &str,
        context: &str,
        target_ratio: Option<f64>,
    ) -> TextCrusherResult {
        let cfg = &self.config;
        let ratio = target_ratio.unwrap_or(cfg.target_ratio).clamp(0.05, 1.0);

        let segments = split_segments(content);
        // A fence inside a list item or block quote can close implicitly and
        // indents relative to its container, so no segment-level selection is
        // safe for it.
        if segments.len() < cfg.min_segments_for_crush || has_fence_in_container(content) {
            return Self::passthrough(content, segments.len());
        }

        let n = segments.len();
        let total_chars: usize = segments.iter().map(|s| s.len()).sum();
        // .max(1) so a tiny input never truncates the budget to 0 (which would
        // admit nothing and silently fall back to a 100% passthrough).
        let target_chars = ((total_chars as f64 * ratio) as usize).max(1);

        let seg_tokens: Vec<Vec<String>> = segments.iter().map(|s| tokens(s)).collect();

        // CJK content: relevance via a local BM25 over the ICU word tokens (the
        // shared ASCII BM25Scorer scores zero terms for CJK). Dispatch on the
        // CONTENT only -- pure-ASCII content keeps the shared scorer even when
        // the query is CJK, so English output stays byte-identical.
        let relevance: Vec<f64> = if segments.iter().any(|s| s.chars().any(is_cjk)) {
            relevance_cjk(&seg_tokens, context)
        } else {
            let seg_refs: Vec<&str> = segments.iter().map(|s| s.as_str()).collect();
            self.scorer
                .score_batch(&seg_refs, context)
                .iter()
                .map(|r| r.score)
                .collect()
        };

        let mut scores = vec![0.0f64; n];
        for i in 0..n {
            let recency = (i as f64 + 1.0) / n as f64;
            let rel = relevance.get(i).copied().unwrap_or(0.0);
            // CJK segments have no spaces, so split_whitespace yields one giant
            // "word" and zero salience; use the already-computed ICU tokens.
            let (salient, word_count) = if segments[i].chars().any(is_cjk) {
                let s = seg_tokens[i].iter().filter(|w| is_salient(w)).count();
                (s, seg_tokens[i].len())
            } else {
                let words: Vec<&str> = segments[i].split_whitespace().collect();
                (words.iter().filter(|w| is_salient(w)).count(), words.len())
            };
            let salience = salient as f64 / (word_count as f64 + 1.0);
            let mut score =
                cfg.w_recency * recency + cfg.w_relevance * rel + cfg.w_salience * salience;
            if segments[i].len() < cfg.min_segment_chars {
                score *= 0.25;
            }
            scores[i] = score;
        }

        // Highest score first; stable tiebreak by index for determinism.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(Ordering::Equal)
                .then(a.cmp(&b))
        });

        let mut kept = vec![false; n];
        let mut seen: HashSet<String> = HashSet::new();
        let mut kept_chars = 0usize;
        let mut kept_count = 0usize;
        for &i in &order {
            if kept_chars >= target_chars {
                break;
            }
            let sh = shingles(&seg_tokens[i], 3);
            if !sh.is_empty() {
                let covered =
                    sh.iter().filter(|s| seen.contains(*s)).count() as f64 / sh.len() as f64;
                if covered >= cfg.near_dup_threshold {
                    continue; // near-duplicate: most shingles already kept
                }
            }
            kept[i] = true;
            kept_count += 1;
            for s in sh {
                seen.insert(s);
            }
            kept_chars += segments[i].len();
        }

        if kept_count == 0 {
            return Self::passthrough(content, n);
        }

        let compressed = (0..n)
            .filter(|&i| kept[i])
            .map(|i| segments[i].as_str())
            .collect::<Vec<_>>()
            .join("\n");
        // Dropping segments can change Markdown context (a dropped divider
        // moves a fence into a list; a mid-line split starts a quoted fence).
        // Keep the input if the output has a fence the input did not.
        let input_blocks = fence_blocks(content);
        if has_fence_in_container(&compressed)
            || fence_blocks(&compressed)
                .iter()
                .any(|b| !input_blocks.contains(b))
        {
            return Self::passthrough(content, n);
        }
        let orig_tok = count_tokens(content);
        let comp_tok = count_tokens(&compressed);
        TextCrusherResult {
            compression_ratio: if orig_tok > 0 {
                comp_tok as f64 / orig_tok as f64
            } else {
                1.0
            },
            compressed,
            original_tokens: orig_tok,
            compressed_tokens: comp_tok,
            kept_segments: kept_count,
            total_segments: n,
        }
    }
}

/// Sentence/line segmentation. Top-level Markdown fenced code blocks (` ``` `
/// or `~~~`) are kept atomic and verbatim so fences are never left unbalanced
/// or re-indented; other lines go to ICU sentence segmentation for CJK-bearing
/// text and to the ASCII splitter otherwise. Fences inside list items or block
/// quotes never reach selection (see [`has_fence_in_container`]).
fn split_segments(text: &str) -> Vec<String> {
    let cjk = text.chars().any(is_cjk);
    let mut segs = Vec::new();
    let mut open_fence: Option<(u8, usize)> = None; // fence byte, run length
    let mut fence_buf: Vec<&str> = Vec::new();

    for line in text.split('\n') {
        if let Some(fence) = open_fence {
            fence_buf.push(line);
            if is_closing_fence(line, fence) {
                segs.push(fence_buf.join("\n"));
                fence_buf.clear();
                open_fence = None;
            }
            continue;
        }
        if let Some(fence) = opening_fence(line) {
            open_fence = Some(fence);
            fence_buf.push(line);
            continue;
        }
        split_line(line, cjk, &mut segs);
    }
    if open_fence.is_some() {
        segs.push(fence_buf.join("\n"));
    }
    segs
}

/// Leading indentation of `line` as (columns, bytes), expanding tabs to the
/// next 4-column tab stop as CommonMark does.
fn leading_indent(line: &str) -> (usize, usize) {
    whitespace_from(line, 0)
}

/// Spaces and tabs at the start of `s`, which begins at column `start_col`:
/// returns (column after the run, bytes in the run), expanding tabs to the
/// next 4-column tab stop as CommonMark does.
fn whitespace_from(s: &str, start_col: usize) -> (usize, usize) {
    let mut cols = start_col;
    let mut bytes = 0;
    for b in s.bytes() {
        match b {
            b' ' => cols += 1,
            b'\t' => cols += 4 - cols % 4,
            _ => break,
        }
        bytes += 1;
    }
    (cols, bytes)
}

/// True if `trimmed` is a valid Markdown ATX heading (`#`..`######` followed
/// by whitespace or end-of-line), excluding GitHub issue references like `#123`.
fn is_atx_heading(trimmed: &str) -> bool {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return false;
    }
    let rest = &trimmed[hashes..];
    rest.is_empty() || rest.starts_with(' ') || rest.starts_with('\t')
}

/// If `s` (starting at column `col`) begins with a CommonMark list marker
/// (`-`, `*`, `+`, `1.` or `1)` followed by a space, tab or end of line),
/// return (content column, bytes up to the content). Tabs expand to 4-column
/// tab stops. A blank marker line or more than four columns of padding counts
/// as one column of padding, as in CommonMark; the returned bytes then cover
/// the whole rest of the line, since it cannot open a fence.
fn list_marker(s: &str, col: usize) -> Option<(usize, usize)> {
    let marker_len = match s.bytes().next() {
        Some(b'-' | b'*' | b'+') => 1,
        _ => {
            let digits = s.bytes().take_while(|b| b.is_ascii_digit()).count();
            let delim = s.as_bytes().get(digits);
            if !(1..=9).contains(&digits) || !matches!(delim, Some(b'.' | b')')) {
                return None;
            }
            digits + 1
        }
    };
    let after_marker = &s[marker_len..];
    if !after_marker.trim_end_matches('\r').is_empty() && !after_marker.starts_with([' ', '\t']) {
        return None;
    }
    let blank = after_marker.trim_end_matches(['\r', ' ', '\t']).is_empty();
    let marker_end = col + marker_len;
    let (cols, ws_bytes) = whitespace_from(after_marker, marker_end);
    if blank || cols - marker_end > 4 {
        return Some((marker_end + 1, s.len()));
    }
    Some((cols, marker_len + ws_bytes))
}

/// If `line` is a valid top-level CommonMark fence opener (at most 3 columns
/// of indentation, 3+ backticks or tildes, no backticks in a backtick fence's
/// info string), return the fence byte and run length.
fn opening_fence(line: &str) -> Option<(u8, usize)> {
    let (lead_cols, lead_bytes) = leading_indent(line);
    if lead_cols > 3 {
        return None;
    }
    let rest = &line[lead_bytes..];
    let ch = *rest
        .as_bytes()
        .first()
        .filter(|&&b| b == b'`' || b == b'~')?;
    let run = rest.bytes().take_while(|&b| b == ch).count();
    if run < 3 || (ch == b'`' && rest[run..].contains('`')) {
        return None;
    }
    Some((ch, run))
}

/// True if `line` is a valid top-level CommonMark closing fence for an open
/// fence of byte `ch` and length `open_len` (at most 3 columns of
/// indentation, at least `open_len` copies of `ch` followed only by spaces or
/// tabs, plus the `\r` of a CRLF line ending).
fn is_closing_fence(line: &str, (ch, open_len): (u8, usize)) -> bool {
    let (lead_cols, lead_bytes) = leading_indent(line);
    if lead_cols > 3 {
        return false;
    }
    let rest = &line[lead_bytes..];
    let run = rest.bytes().take_while(|&b| b == ch).count();
    run >= open_len
        && rest[run..]
            .trim_end_matches('\r')
            .bytes()
            .all(|b| b == b' ' || b == b'\t')
}

/// How a CommonMark HTML block ends: at the first line containing a marker
/// (comments, processing instructions, declarations, CDATA, raw-text tags), or
/// at a blank line (any other tag).
#[derive(Clone, Copy)]
enum HtmlBlockEnd {
    Marker(&'static str),
    BlankLine,
}

/// If `line` (at most 3 columns of indentation) may start a CommonMark HTML
/// block, return how it ends. Deliberately broader than CommonMark: any `<` +
/// letter counts as a tag, so a fence-like line inside is never misread.
fn html_block_start(line: &str) -> Option<HtmlBlockEnd> {
    let (lead_cols, lead_bytes) = leading_indent(line);
    let rest = line[lead_bytes..].to_ascii_lowercase();
    if lead_cols > 3 || !rest.starts_with('<') {
        return None;
    }
    for tag in ["pre", "script", "style", "textarea"] {
        let after = rest[1..].strip_prefix(tag);
        if after.is_some_and(|a| a.is_empty() || a.starts_with([' ', '\t', '>', '\r'])) {
            return Some(HtmlBlockEnd::Marker(match tag {
                "pre" => "</pre>",
                "script" => "</script>",
                "style" => "</style>",
                _ => "</textarea>",
            }));
        }
    }
    let starts_tag = |prefix: &str| {
        rest.strip_prefix(prefix)
            .is_some_and(|r| r.starts_with(|c: char| c.is_ascii_alphabetic()))
    };
    // A tag name (letter, then letters, digits or hyphens) ends at whitespace,
    // `>`, `/` or end of line; an autolink such as `<https://x>` does not.
    let html_tag_name_end = |r: &str| {
        let name = r
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'-')
            .count();
        r.starts_with(|c: char| c.is_ascii_alphabetic())
            && (r.len() == name || matches!(r.as_bytes()[name], b' ' | b'\t' | b'\r' | b'>' | b'/'))
    };
    if rest.starts_with("<!--") {
        Some(HtmlBlockEnd::Marker("-->"))
    } else if rest.starts_with("<?") {
        Some(HtmlBlockEnd::Marker("?>"))
    } else if rest.starts_with("<![cdata[") {
        Some(HtmlBlockEnd::Marker("]]>"))
    } else if starts_tag("<!") {
        Some(HtmlBlockEnd::Marker(">"))
    } else if html_tag_name_end(rest[1..].strip_prefix('/').unwrap_or(&rest[1..])) {
        Some(HtmlBlockEnd::BlankLine)
    } else {
        None
    }
}

/// A CommonMark blank line: only spaces and tabs (plus the CR of a CRLF).
/// Unicode whitespace such as U+00A0 is text, so `str::trim` does not apply.
fn is_blank_line(line: &str) -> bool {
    line.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r'))
}

/// True if `line` ends an HTML block that ends at `end`. `skip` bytes of the
/// lowercased line are ignored (the opener on the block's first line).
fn ends_html_block(line: &str, end: HtmlBlockEnd, skip: usize) -> bool {
    match end {
        HtmlBlockEnd::Marker(m) => line
            .to_ascii_lowercase()
            .get(skip..)
            .is_some_and(|rest| rest.contains(m)),
        HtmlBlockEnd::BlankLine => is_blank_line(line),
    }
}

/// Every top-level fenced block in `text`, byte-for-byte from opener to
/// closer (or to EOF, trailing blank lines included).
fn fence_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut open: Option<(u8, usize)> = None;
    for line in text.split('\n') {
        if let Some(fence) = open {
            cur.push(line);
            if is_closing_fence(line, fence) {
                blocks.push(cur.join("\n"));
                cur.clear();
                open = None;
            }
        } else if let Some(fence) = opening_fence(line) {
            open = Some(fence);
            cur.push(line);
        }
    }
    if open.is_some() {
        blocks.push(cur.join("\n"));
    }
    blocks
}

/// True if a backtick or tilde fence may open inside a list item or block
/// quote (after any chain of container markers on one line, such as `- - `,
/// `> 1. ` or a bare `100.`, or on a line indented to an open item's content
/// column), sits indented 4+ columns where it is not a fence at all, or sits
/// inside an HTML block (such as a multiline comment), where it is raw HTML.
/// Deliberately conservative; a false positive only skips compression.
fn has_fence_in_container(text: &str) -> bool {
    let cjk = text.chars().any(is_cjk);
    let is_fence = |s: &str| s.starts_with("```") || s.starts_with("~~~");
    // Content columns of the open list items, outermost first.
    let mut open_items: Vec<usize> = Vec::new();
    // A top-level fence being skipped: its lines are code, not containers.
    let mut top_fence: Option<(u8, usize)> = None;
    // A possible HTML block: its lines are raw HTML, so a fence-like line in
    // it is never a top-level fence. It may be a misread (an autolink such as
    // `<https://x>` is not HTML), so container markers are still tracked.
    let mut html_block: Option<HtmlBlockEnd> = None;
    let mut prev_blank = true;
    for line in text.split('\n') {
        if let Some(fence) = top_fence {
            if is_closing_fence(line, fence) {
                top_fence = None;
            }
            continue;
        }
        let in_html = html_block.is_some();
        if html_block.is_some_and(|end| ends_html_block(line, end, 0)) {
            html_block = None;
        }
        if is_blank_line(line) {
            prev_blank = true;
            continue;
        }
        // In an HTML block a fence marker is raw HTML, but the splitter would
        // read it as a fence. Elsewhere, text that is not a fence can still
        // become a segment that opens one (a non-breaking space before the
        // backticks, or a mid-line split at a sentence end). A whole line
        // that is no opener (backticks in its info string, as in the inline
        // span ```` ```sample``` ````) stays inline once joined, unless the
        // splitter cuts it and selection can drop its closing run.
        if line.contains("```") || line.contains("~~~") {
            if opening_fence(line).is_some() {
                if in_html {
                    return true;
                }
            } else {
                let mut segs = Vec::new();
                split_line(line, cjk, &mut segs);
                if segs
                    .iter()
                    .any(|s| opening_fence(s).is_some() || (is_fence(s) && s.trim() != line.trim()))
                {
                    return true;
                }
            }
        }
        // A line indented less than an item's content column ends that item
        // (and its children) but leaves enclosing items open, unless it may
        // be a lazy paragraph continuation (no blank line before, and it does
        // not start a block); keeping the item open is the safe guess.
        let (indent, lead_bytes) = leading_indent(line);
        let rest = &line[lead_bytes..];
        let starts_block = rest.starts_with('>')
            || is_thematic_break(rest)
            || list_marker(rest, indent).is_some()
            || is_fence(rest)
            || is_atx_heading(rest);
        if prev_blank || starts_block {
            while open_items.last().is_some_and(|&col| indent < col) {
                open_items.pop();
            }
        }
        prev_blank = false;
        // Strip every container marker that opens on this line.
        let (mut col, mut pos, mut in_container) = (indent, lead_bytes, false);
        loop {
            let rest = &line[pos..];
            if let Some(quoted) = rest.strip_prefix('>') {
                let (c, b) = whitespace_from(quoted, col + 1);
                (col, pos, in_container) = (c, pos + 1 + b, true);
            } else if is_thematic_break(rest) {
                break;
            } else if let Some((content_col, bytes)) = list_marker(rest, col) {
                open_items.push(content_col);
                let (c, b) = whitespace_from(&rest[bytes..], content_col);
                (col, pos, in_container) = (c, pos + bytes + b, true);
            } else {
                break;
            }
        }
        // A fence indented 4+ columns is code or paragraph text, but trimming
        // it for a segment would turn it into a real fence.
        if (in_container || !open_items.is_empty() || indent > 3) && is_fence(&line[pos..]) {
            return true;
        }
        if !in_container && !in_html {
            top_fence = opening_fence(line);
            // The opener line can also close the block (`<!-- note -->`).
            html_block = html_block_start(line).filter(|&end| !ends_html_block(line, end, 2));
        }
    }
    false
}

/// Strip leading Markdown block-container prefixes (`>`, `-`, `*`, `+` + space)
/// so nested list markers like `> 1.` or `- 1.` are recognized as start-of-item.
fn strip_markdown_container_prefixes(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim_start();
        if let Some(rest) = trimmed
            .strip_prefix("> ")
            .or_else(|| trimmed.strip_prefix("- "))
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "))
        {
            s = rest;
        } else {
            return trimmed;
        }
    }
}

/// True if `cur` ends with a non-terminal dot (a standalone numbered-list
/// prefix like `1.`, `> 1.`, `- 1.` at the start of the segment, or a
/// non-sentence-ending abbreviation like `e.g.`, `i.e.`, `Fig.`, `Dr.`).
fn ends_with_non_terminal_dot(cur: &str, rest_after_ws: &str) -> bool {
    let trimmed = cur.trim();
    if !trimmed.ends_with('.') {
        return false;
    }
    let last_word = trimmed.split_whitespace().last().unwrap_or("");
    let stem = &last_word[..last_word.len() - 1];
    if stem.is_empty() {
        return true; // bare "." or "..."
    }
    // Numbered list item ONLY when `N.` is the sole token after legal Markdown
    // container prefixes (never a sentence-ending year like "began in 2019.").
    if stem.bytes().all(|b| b.is_ascii_digit()) {
        let after_containers = strip_markdown_container_prefixes(trimmed);
        return after_containers.split_whitespace().count() == 1;
    }
    let lower = stem.to_ascii_lowercase();
    // Potentially terminal abbreviations ("etc.", "Inc.", "Ltd.") suppress split
    // only when followed by a lowercase continuation (or, for "etc.", a balanced
    // lowercase parenthetical continuation).
    if matches!(lower.as_str(), "inc" | "ltd") {
        return rest_after_ws
            .chars()
            .next()
            .is_some_and(|c| c.is_lowercase());
    }
    if lower == "etc" {
        let mut it = rest_after_ws.chars();
        return match it.next() {
            Some(c) if c.is_lowercase() => true,
            Some('(') => {
                if !it.next().is_some_and(|c| c.is_lowercase()) {
                    return false;
                }
                let mut depth = 0usize;
                let mut close_byte = None;
                for (bidx, ch) in rest_after_ws.char_indices() {
                    if ch == '(' {
                        depth += 1;
                    } else if ch == ')' {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            close_byte = Some(bidx);
                            break;
                        }
                    }
                }
                if let Some(close) = close_byte {
                    // After the parenthetical, an uppercase word starts a new
                    // sentence ("Restart ...", "SSH into ...") unless it is an
                    // ALL-CAPS conjunction continuing this one ("OR fall back").
                    let after_paren = rest_after_ws[close + 1..].trim_start();
                    let next_word = after_paren.split_whitespace().next().unwrap_or("");
                    let starts_upper = next_word.chars().next().is_some_and(|c| c.is_uppercase());
                    !starts_upper
                        || matches!(
                            next_word.trim_end_matches([',', ';', ':']),
                            "OR" | "AND" | "NOR" | "BUT"
                        )
                } else {
                    true
                }
            }
            _ => false,
        };
    }
    matches!(
        lower.as_str(),
        "e.g"
            | "i.e"
            | "vs"
            | "fig"
            | "dr"
            | "mr"
            | "mrs"
            | "ms"
            | "prof"
            | "no"
            | "vol"
            | "ref"
            | "approx"
            | "st"
    )
}

/// Segments of one non-fence line: ICU for CJK-bearing documents, ASCII
/// otherwise.
fn split_line(line: &str, cjk: bool, segs: &mut Vec<String>) {
    if cjk {
        split_line_icu(line, segs);
    } else {
        split_line_ascii(line, segs);
    }
}

/// True if `trimmed` is a CommonMark thematic break (3+ of one of `-`, `*`,
/// `_`, with only spaces or tabs between), which is not a list marker.
fn is_thematic_break(trimmed: &str) -> bool {
    let body = trimmed.trim_end_matches(['\r', ' ', '\t']);
    let Some(ch) = body.chars().next().filter(|c| matches!(c, '-' | '*' | '_')) else {
        return false;
    };
    body.chars().all(|c| c == ch || c == ' ' || c == '\t')
        && body.chars().filter(|&c| c == ch).count() >= 3
}

/// ASCII path for one non-fence line: splits on `.`/`!`/`?` + whitespace while
/// guarding against abbreviations and numbered lists.
fn split_line_ascii(line: &str, segs: &mut Vec<String>) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    // Keep valid ATX Markdown headings and pipe table rows intact.
    if is_atx_heading(trimmed) || (trimmed.starts_with('|') && trimmed.ends_with('|')) {
        segs.push(trimmed.to_string());
        return;
    }
    let mut cur = String::new();
    let mut prev_term = false;
    for (byte_idx, c) in trimmed.char_indices() {
        if prev_term && c.is_whitespace() {
            let rest_after_ws = trimmed[byte_idx + c.len_utf8()..].trim_start();
            if !ends_with_non_terminal_dot(&cur, rest_after_ws) {
                let s = cur.trim();
                if !s.is_empty() {
                    segs.push(s.to_string());
                }
                cur.clear();
                prev_term = false;
                continue;
            }
        }
        cur.push(c);
        prev_term = matches!(c, '.' | '!' | '?');
    }
    let s = cur.trim();
    if !s.is_empty() {
        segs.push(s.to_string());
    }
}

/// CJK path for one non-fence line: ICU/UAX#29 sentence boundaries, then the
/// length fallback.
fn split_line_icu(line: &str, segs: &mut Vec<String>) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    let mut out = Vec::new();
    let mut prev = 0usize;
    for b in SENTENCE_SEGMENTER.segment_str(trimmed) {
        if b > prev {
            let s = trimmed[prev..b].trim();
            if !s.is_empty() {
                out.push(s.to_string());
            }
            prev = b;
        }
    }
    if prev < trimmed.len() {
        let s = trimmed[prev..].trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
    }
    segs.extend(apply_length_fallback(out));
}

/// Mandatory terminator-sparse fallback: split any over-long CJK-bearing segment
/// on whitespace / CJK secondary punctuation, then a hard char cap.
fn apply_length_fallback(segs: Vec<String>) -> Vec<String> {
    let cap = 60usize;
    let hard = 40usize;
    let mut out = Vec::new();
    for s in segs {
        if s.chars().count() <= cap || !s.chars().any(is_cjk) {
            out.push(s);
            continue;
        }
        let mut piece = String::new();
        for c in s.chars() {
            piece.push(c);
            let n = piece.chars().count();
            let soft = c.is_whitespace() || matches!(c, '、' | '，' | '；' | '：' | '·' | '…');
            if (soft && n >= hard / 2) || n >= hard {
                let t = piece.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                piece.clear();
            }
        }
        let t = piece.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
    }
    out
}

/// Word-unit tokenization for shingles/relevance, dispatched on content: ICU
/// word segmentation for CJK, the original ASCII alnum-run tokenizer otherwise.
fn tokens(text: &str) -> Vec<String> {
    if text.chars().any(is_cjk) {
        tokens_icu(text)
    } else {
        tokens_ascii(text)
    }
}

/// ASCII path (unchanged): lowercased alphanumeric/underscore runs.
fn tokens_ascii(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            for lc in c.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Fold full-width ASCII variants (Ａ-Ｚ, ０-９, full-width punctuation) to their
/// half-width form, and the ideographic space to a normal space. Real CJK text
/// mixes these with normal ASCII; folding makes a token match regardless of
/// width. Only the internal token KEY is folded -- the kept output stays verbatim.
fn width_fold(c: char) -> char {
    match c as u32 {
        0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
        0x3000 => ' ',
        _ => c,
    }
}

/// CJK path: ICU WordSegmenter (dictionary) word units; width-folded, lowercased.
fn tokens_icu(text: &str) -> Vec<String> {
    let seg = *WORD_SEGMENTER;
    let mut out = Vec::new();
    let mut prev = 0usize;
    for b in seg.segment_str(text) {
        if b > prev {
            let w = text[prev..b].trim();
            if !w.is_empty() && w.chars().any(|c| c.is_alphanumeric()) {
                out.push(w.chars().map(width_fold).collect::<String>().to_lowercase());
            }
            prev = b;
        }
    }
    out
}

/// BM25 relevance over the segments' ICU word tokens. This is INTENTIONALLY a
/// separate scorer from the shared [`BM25Scorer`](crate::relevance): that one is
/// parity-locked to Python and tokenizes with an ASCII-only regex, so it scores
/// zero terms for CJK and cannot be reused here. This variant takes pre-computed
/// ICU word tokens and uses textbook BM25 (k1=1.2, b=0.75) -- deliberately NOT
/// BM25Scorer's ASCII-tuned k1=1.5 + long-identifier bonus, which don't transfer
/// to CJK words. The `+1` inside the idf log keeps it non-negative; output is
/// max-normalized to [0, 1] to match the shared scorer's range in the weighting.
fn relevance_cjk(seg_tokens: &[Vec<String>], context: &str) -> Vec<f64> {
    use std::collections::HashMap;
    let n = seg_tokens.len();
    let qtokens: HashSet<String> = tokens(context).into_iter().collect();
    if n == 0 || qtokens.is_empty() {
        return vec![0.0; n];
    }
    let mut df: HashMap<&str, usize> = HashMap::new();
    for toks in seg_tokens {
        let uniq: HashSet<&str> = toks.iter().map(|s| s.as_str()).collect();
        for t in uniq {
            *df.entry(t).or_insert(0) += 1;
        }
    }
    let nf = n as f64;
    let idf = |t: &str| -> f64 {
        let d = *df.get(t).unwrap_or(&0) as f64;
        (((nf - d + 0.5) / (d + 0.5)) + 1.0).ln()
    };
    let (k1, b) = (1.2_f64, 0.75_f64);
    let avgdl = (seg_tokens.iter().map(|t| t.len()).sum::<usize>() as f64 / nf).max(1.0);
    let mut out = vec![0.0f64; n];
    for (i, toks) in seg_tokens.iter().enumerate() {
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in toks {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }
        let dl = toks.len() as f64;
        let mut score = 0.0;
        for q in &qtokens {
            if let Some(&f) = tf.get(q.as_str()) {
                let f = f as f64;
                score += idf(q) * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl));
            }
        }
        out[i] = score;
    }
    let max = out.iter().cloned().fold(0.0f64, f64::max);
    if max > 0.0 {
        for s in &mut out {
            *s /= max;
        }
    }
    out
}

fn shingles(words: &[String], k: usize) -> HashSet<String> {
    let mut set = HashSet::new();
    if words.is_empty() {
        return set;
    }
    if words.len() < k {
        // Short segment: emit every sub-window (1..=len) so identical/overlapping
        // short segments still near-dup-match each other. (They can't match a
        // longer segment's k-grams, but short segments are score-penalized and
        // rarely survive selection anyway.)
        for size in 1..=words.len() {
            for w in words.windows(size) {
                set.insert(w.join("\u{1}"));
            }
        }
        return set;
    }
    for w in words.windows(k) {
        set.insert(w.join("\u{1}"));
    }
    set
}

/// A word carries specific, hard-to-reconstruct information if it has a digit,
/// is an error/status keyword, is ALLCAPS (2+ letters), or is a dotted
/// identifier (`foo.bar`).
fn is_salient(word: &str) -> bool {
    if word.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    let lower = word
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    if KEYWORDS.contains(&lower.as_str()) {
        return true;
    }
    let alpha: Vec<char> = word.chars().filter(|c| c.is_alphabetic()).collect();
    if alpha.len() >= 2 && alpha.iter().all(|c| c.is_uppercase()) {
        return true;
    }
    if let Some(dot) = word.find('.') {
        let a = &word[..dot];
        let b = &word[dot + 1..];
        if !a.is_empty()
            && !b.is_empty()
            && a.chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_')
            && b.chars()
                .next()
                .is_some_and(|c| c.is_alphabetic() || c == '_')
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(n: usize) -> String {
        (0..n)
            .map(|i| format!("Sentence number {i} describes a distinct topic {i} in some detail."))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn extractive_and_compresses() {
        let content = doc(40);
        let r = TextCrusher::default().compress(&content, "", Some(0.3));
        assert!(r.compressed_tokens < r.original_tokens);
        // extractive: every output word appears in the input
        let orig: HashSet<&str> = content.split_whitespace().collect();
        assert!(r.compressed.split_whitespace().all(|w| orig.contains(w)));
    }

    #[test]
    fn deterministic() {
        let content = doc(40);
        let tc = TextCrusher::default();
        assert_eq!(
            tc.compress(&content, "", Some(0.4)).compressed,
            tc.compress(&content, "", Some(0.4)).compressed
        );
    }

    #[test]
    fn passthrough_when_small() {
        let r = TextCrusher::default().compress("one. two. three.", "", None);
        assert_eq!(r.compression_ratio, 1.0);
    }

    #[test]
    fn cjk_splits_on_full_width_terminators() {
        let zh = "今天天气很好。我们去公园散步。然后回家吃饭。下午还要开会。晚上看电影。";
        let segs = split_segments(zh);
        assert!(
            segs.len() >= 4,
            "expected multiple CJK sentences, got {segs:?}"
        );
        for s in &segs {
            assert!(zh.contains(s.as_str()), "segment not verbatim: {s}");
        }
    }

    #[test]
    fn cjk_terminator_sparse_length_fallback() {
        // a long flowing CJK run with NO terminators must STILL split (the fallback)
        let zh = "机器学习模型从数据中学习特征并识别模式进行预测的系统会不断地调整参数\
                  以最小化误差从而提升准确率这是一段很长的没有任何标点的中文用来测试兜底\
                  切分是否生效以及能否产生多个段落供后续打分与去重使用确保不会整段透传";
        assert!(
            split_segments(zh).len() >= 2,
            "terminator-sparse CJK must still split into multiple segments"
        );
    }

    #[test]
    fn cjk_tokens_not_one_giant_token() {
        // the old ASCII tokenizer collapsed a whole Han run into ONE token
        assert!(
            tokens("数据库连接失败重试三次").len() >= 3,
            "CJK run must yield multiple word-ish tokens"
        );
    }

    #[test]
    fn fullwidth_ascii_folds_to_halfwidth() {
        // full-width "ＡＰＩ" inside CJK must fold to the same token as "api",
        // so dedup/relevance match across width variants.
        let toks = tokens("认证ＡＰＩ密钥");
        assert!(
            toks.iter().any(|t| t == "api"),
            "full-width ASCII should fold to 'api': {toks:?}"
        );
        // full-width digits too
        assert!(
            tokens("端口８０８０").iter().any(|t| t == "8080"),
            "full-width digits should fold"
        );
    }

    #[test]
    fn cjk_relevance_keeps_query_match() {
        let needle = "认证令牌的缓存策略采用最近最少使用淘汰算法来管理过期。";
        let filler = "今天天气很好。我们去公园散步。然后回家吃饭。下午还要开会。\
                      晚上看电影。明天继续工作。周末去爬山。后天有个会议。";
        let doc = format!("{filler}{needle}{filler}");
        let r = TextCrusher::default().compress(&doc, "认证令牌缓存策略", Some(0.3));
        assert!(r.compressed_tokens < r.original_tokens, "should compress");
        assert!(
            r.compressed.contains("认证令牌"),
            "query-relevant CJK sentence must survive selection: {}",
            r.compressed
        );
    }

    #[test]
    fn mixed_cjk_latin_keeps_ascii_terms_and_compresses() {
        let content = "系统启动失败。认证模块超时。\nERROR: connection refused at host.\n\
                       数据库连接池耗尽。重试机制触发。服务降级处理完成。请检查日志。";
        let r = TextCrusher::default().compress(content, "ERROR connection", Some(0.5));
        assert!(r.compression_ratio < 1.0, "mixed content must compress");
        assert!(r.original_tokens > 5, "must not collapse CJK to one token");
        assert!(
            r.compressed.contains("ERROR"),
            "ASCII term relevant to the query must survive: {}",
            r.compressed
        );
    }

    #[test]
    fn korean_tokenizes_and_splits() {
        let ko = "인증 토큰의 캐시 전략은 최근 최소 사용 알고리즘으로 관리된다。\
                  세션은 만료 시간에 따라 자동으로 정리된다。";
        assert!(
            tokens(ko).len() >= 4,
            "Korean must yield multiple tokens via ICU"
        );
        assert!(split_segments(ko).len() >= 2, "Korean sentences must split");
    }

    #[test]
    fn japanese_no_space_tokenizes_via_dictionary() {
        // Japanese has no spaces; ICU dictionary segmentation must still split
        // this into multiple word tokens (whitespace-splitting would give one).
        let ja = "認証トークンのキャッシュ戦略は最近最少使用アルゴリズムで管理される。\
                  セッションは有効期限に従って自動的に整理される。";
        assert!(
            tokens(ja).len() >= 5,
            "Japanese must split into multiple ICU tokens"
        );
        assert!(
            split_segments(ja).len() >= 2,
            "Japanese sentences must split on 。"
        );
    }

    #[test]
    fn cjk_token_count_and_ratio_are_sane() {
        let zh = "系统架构遵循微服务模式。每个服务拥有自己的数据存储和接口。".repeat(20);
        let r = TextCrusher::default().compress(&zh, "", Some(0.4));
        assert!(
            r.original_tokens > 10,
            "CJK token count must not collapse to 1"
        );
        assert!(r.compressed_tokens < r.original_tokens);
        assert!(r.compression_ratio > 0.0 && r.compression_ratio <= 1.0);
    }

    #[test]
    fn ascii_content_unchanged_even_with_cjk_query() {
        // C-fix: dispatch is on CONTENT, not query. A CJK query against pure-ASCII
        // content must take the unchanged ASCII path (shared BM25Scorer).
        let content = doc(40);
        let with_ascii_q = TextCrusher::default().compress(&content, "topic 7", Some(0.3));
        let with_cjk_q = TextCrusher::default().compress(&content, "主题 七", Some(0.3));
        // ASCII content compresses identically regardless of the query script
        assert_eq!(with_ascii_q.total_segments, with_cjk_q.total_segments);
        assert!(with_cjk_q.compressed_tokens < with_cjk_q.original_tokens);
    }

    #[test]
    fn markdown_code_fences_remain_balanced() {
        let md = "\
# Architecture Overview\n\n\
The proxy inspects every tool output before forwarding. See e.g. the router module.\n\n\
1. First step parses the request.\n\
2. Second step routes each block.\n\
3. Third step compresses payloads.\n\n\
```python\n\
def compress(block):\n\
    if not block:\n\
        return block\n\
    return fold(block)\n\
```\n\n\
More prose about caching and latency targets. Another sentence about metrics.\n\
Final sentence summarizing throughput and safety guarantees.\n";
        let r = TextCrusher::default().compress(md, "compress fold", Some(0.4));
        let fence_count = r
            .compressed
            .lines()
            .filter(|l| l.trim().starts_with("```"))
            .count();
        assert_eq!(fence_count % 2, 0, "unbalanced fences:\n{}", r.compressed);
        // Abbreviations and numbered lists must not split into broken stubs.
        let segs = split_segments("See e.g. the router. 1. First step works.");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0], "See e.g. the router.");
        assert_eq!(segs[1], "1. First step works.");

        // Sentence-ending years and terminal `etc.` must still split sentences.
        let years = split_segments("The rollout began in 2019. The migration ended in 2020. Tools like grep, sed, etc. Next sentence starts here.");
        assert_eq!(years.len(), 4);

        // Inline triple-backtick code span on its own line must NOT open a fence.
        let inline_span = "```sample implementation```\nSentence one. Sentence two.";
        let span_segs = split_segments(inline_span);
        assert_eq!(span_segs.len(), 3);
        // Nor send the whole document through uncompressed.
        let span_doc = format!(
            "```sample implementation```\n{}",
            "Routine status line with enough words to rank.\n".repeat(20)
        );
        let span_out = TextCrusher::default().compress(&span_doc, "", Some(0.5));
        assert!(span_out.compressed.len() < span_doc.len());
        // A span the sentence splitter cuts apart could lose its closing run.
        let split_span = "# Recovery\nOverview.\nLinux.\nmacOS.\nWindows.\n\n\
                          ```Check `--force` before restarting the service. Wait.```";
        let split_out = TextCrusher::default().compress(split_span, "", None);
        assert_eq!(split_out.compressed, split_span);

        // Inside a real fence, ```example is code, NOT a closing delimiter.
        let nested_text = "```md\n```example\nbody\n```\nAfter.";
        let nested_segs = split_segments(nested_text);
        assert_eq!(nested_segs.len(), 2);
        assert!(nested_segs[0].contains("body"));

        // Issue reference `#123` is prose, not a heading, so it still splits.
        let issue = split_segments("#123 closed the report. Follow-up tracked here.");
        assert_eq!(issue.len(), 2);

        // Nested Markdown numbered lists (`> 1.`, `- 1.`) stay intact.
        let nested_list =
            split_segments("> 1. Verify the deployment config.\n- 2. Restart workers.");
        assert_eq!(nested_list.len(), 2);
        assert_eq!(nested_list[0], "> 1. Verify the deployment config.");
        assert_eq!(nested_list[1], "- 2. Restart workers.");

        // Parenthetical continuation after `etc.` stays attached (including nested
        // Markdown links and ALL-CAPS conjunctions), while a new labeled instruction
        // `(optional) Restart...` splits cleanly.
        let paren = split_segments("Use tar, etc. (if installed) to unpack the archive.");
        assert_eq!(paren.len(), 1);
        let md_link =
            split_segments("Use tar, etc. (see [docs](https://example.com)) OR fall back.");
        assert_eq!(md_link.len(), 1);
        let labeled = split_segments("Install grep, sed, etc. (optional) Restart the service.");
        assert_eq!(labeled.len(), 2);
        assert_eq!(
            split_segments("Install grep, sed, etc. (optional) SSH into the server."),
            vec!["Install grep, sed, etc.", "(optional) SSH into the server."]
        );

        // Indented 4-space backticks inside a top-level fence are literal code, not a closer.
        let indented_closer = "```text\n    ```\n```\nThe service accepts local requests.";
        let ind_segs = split_segments(indented_closer);
        assert_eq!(ind_segs.len(), 2);
        assert_eq!(ind_segs[1], "The service accepts local requests.");

        // Company suffixes split before a new capitalized sentence, stay joined before lowercase.
        assert_eq!(
            split_segments("The contract went to Acme Inc. Delivery begins Monday.").len(),
            2
        );
        assert_eq!(split_segments("Acme Inc. announced the deal.").len(), 1);
    }

    /// Inputs with a fence inside a list item (each must pass through unchanged).
    const LIST_FENCE_FIXTURES: &[&str] = &[
        "- Example\n\n    ```sh\n    echo inner\n\n```\necho outer\n```\n\nFollowing paragraph.",
        "- Example\n  ```sh\n\tdeploy_widget --fast\n  ```\nAfter the list.",
        "- Example\n  ```sh\n  echo shell_example\nNotes.\n  ```python\n  print(python_example)\n  ```",
        "1.   Example\n     ```sh\n     echo shell_example\n\n    ```\n```python\nprint(python_example)\n```",
        "- ```sh\n  cmd_one\n- ```sh\n  cmd_two\n- ```sh\n  cmd_three\n- ```sh\n  cmd_four",
        "- Run this example:\n  ```sh\n  echo hi\n    ```\nAfter the list.",
        "- ```sh\n  echo example\n    ```\n\nFollowing paragraph.",
        "1. ```\n   echo example\n   ```\nFollowing paragraph.",
        "- Example\n  ~~~sh\n  echo tilde\n  ~~~\nAfter the list.",
        // Tab after the marker: content column 4, so the fence is in the item.
        "-\t```sh\n    echo example\n    ```\nAfter.",
        "2)\t```sh\n    echo example\n    ```\nAfter.",
        // Devin: ordered list with fenced items, then two-space top-level fences.
        "1. First example\n   ```sh\n   echo one\n   ```\n2. Second example\n   ```sh\n   echo two\n   ```\n3. Third example\n   ```sh\n   echo three\n   ```\n\n  ```sh\n  standalone_a\n  ```\n\n  ```sh\n  standalone_b\n  ```\n\n  ```sh\n  standalone_c\n  ```",
        // Devin: list fence open at EOF with trailing blank lines.
        "- Example\n  ```sh\n  echo shell_example\n\n\n",
        // Dedenting from a tab-delimited child keeps the parent item open.
        "100. Parent\n     -\tChild\n\n     ```sh\n     echo example\n     ```",
        // Padding wider than four columns, or a blank marker line, counts as
        // one column, so the content column is 5.
        "100. \t\tprintf hello\n\n     ```sh\n     echo example\n     ```",
        "100. \t\n     ```sh\n     echo example\n     ```",
    ];

    /// Top-level fence inputs that are still compressed segment by segment.
    const TOP_LEVEL_FENCE_FIXTURES: &[&str] = &[
        "```text\n    ```\n```\nThe service accepts local requests.",
        "```md\n```example\nbody\n```\nAfter.",
        "```python\ndef compress(block):\n    return fold(block)\n```\nMore prose about caching.",
        "Intro to the tail example.\n```sh\necho shell_example\n\n\n",
        "  ```sh\n  echo indented_top_level\n  ```\nAfter the fence.",
    ];

    #[test]
    fn list_item_fences_pass_through_unchanged() {
        for fixture in LIST_FENCE_FIXTURES {
            assert!(has_fence_in_container(fixture), "not detected:\n{fixture}");
            let content = format!("{}\n{fixture}", doc(20));
            let r = TextCrusher::default().compress(&content, "echo shell_example", Some(0.1));
            assert_eq!(r.compressed, content);
            assert_eq!(r.compression_ratio, 1.0);
        }
        for fixture in TOP_LEVEL_FENCE_FIXTURES {
            assert!(
                !has_fence_in_container(fixture),
                "false positive:\n{fixture}"
            );
        }
        // A fence after a list ends the list, so the document still compresses.
        assert!(!has_fence_in_container(
            "1. First step.\n2. Second step.\n\n```sh\necho hi\n```"
        ));
    }

    #[test]
    fn closer_suffix_is_markdown_whitespace_only() {
        // U+00A0 after the backticks is not Markdown whitespace, so that line
        // is code and the block ends at the real closer.
        let block = "```\nfirst line\n```\u{a0}\nsecond line\n```";
        assert_eq!(
            split_segments(&format!("{block}\nFollowing paragraph.")),
            vec![block, "Following paragraph."]
        );
        let crlf = "```\r\ncode \r\n``` \t\r";
        assert_eq!(
            split_segments(&format!("{crlf}\nAfter.\r")),
            vec![crlf, "After."]
        );
    }

    #[test]
    fn top_level_fence_open_at_eof_keeps_trailing_lines() {
        assert_eq!(
            split_segments("Intro to the tail example.\n```sh\necho shell_example\n\n\n"),
            vec![
                "Intro to the tail example.",
                "```sh\necho shell_example\n\n\n"
            ]
        );
    }

    #[test]
    fn compressed_output_never_unbalances_fences() {
        for fixture in LIST_FENCE_FIXTURES.iter().chain(TOP_LEVEL_FENCE_FIXTURES) {
            for content in [
                format!("{}\n{fixture}", doc(15)),
                format!("{fixture}\n{}", doc(15)),
                format!("{}\n{fixture}\n{}", doc(8), doc(8)),
            ] {
                let input_blocks: HashSet<String> = fence_blocks(&content).into_iter().collect();
                for query in [
                    "",
                    "echo shell_example python_example deploy_widget cmd_one",
                ] {
                    for ratio in [0.1, 0.3, 0.5, 0.8] {
                        let out = TextCrusher::default().compress(&content, query, Some(ratio));
                        for block in fence_blocks(&out.compressed) {
                            assert!(
                                input_blocks.contains(&block),
                                "fence block not byte-identical to an input block (ratio {ratio}, query {query:?}):\n{block:?}\n--- output ---\n{}",
                                out.compressed
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn conjunction_with_trailing_comma_continues_etc_parenthetical() {
        assert_eq!(
            split_segments("Use tar, etc. (if installed) OR, failing that, unzip the archive."),
            vec!["Use tar, etc. (if installed) OR, failing that, unzip the archive."]
        );
    }

    /// Reviewer cases: a bare empty marker before an indented fence, and a
    /// fence opened under two list markers on one line.
    #[test]
    fn empty_marker_and_stacked_marker_fences_pass_through() {
        let prefix = format!(
            "{}\n",
            "Routine status line with enough words to rank.\n".repeat(20)
        );
        for fixture in [
            "100.\n     ```sh\n     echo example\n     ```\n",
            "- - ```sh\n    echo example\n",
        ] {
            let input = format!("{prefix}{fixture}");
            let r = TextCrusher::default().compress(&input, "echo example", Some(0.1));
            assert_eq!(r.compressed, input);
        }
    }

    /// Reviewer case: a multiline HTML comment holding a tilde fence marker,
    /// then a real fence in a list item. The marker is HTML, not a fence, so
    /// the list fence must still force a passthrough.
    #[test]
    fn fence_marker_in_html_comment_does_not_hide_list_fence() {
        let input = format!(
            "{}<!--\n~~~markdown\n-->\n- Run the check:\n  ```sh\n  echo migration safeguards\n  ```\n",
            "Routine status line with enough words to rank.\n".repeat(20)
        );
        let r = TextCrusher::default().compress(&input, "migration safeguards", Some(0.05));
        assert_eq!(r.compressed, input);
    }

    /// Devin case: an autolink looks like an HTML block opener, but a quoted
    /// fence right after it must still force a passthrough.
    #[test]
    fn quoted_fence_after_autolink_passes_through() {
        let input = format!(
            "{}<https://example.com>\n> ```sh\n> echo migration safeguards\n> ```\n",
            "Routine status line with enough words to rank.\n".repeat(20)
        );
        let r = TextCrusher::default().compress(&input, "migration safeguards", Some(0.05));
        assert_eq!(r.compressed, input);
    }

    /// Devin cases: a lazy paragraph continuation keeps a list item open, so a
    /// later fence at the item's content column is nested; a non-breaking
    /// space or a sentence end before backticks becomes a fence once trimmed.
    #[test]
    fn lazy_continuation_and_trimmed_fence_text_pass_through() {
        let prefix = "Routine status line with enough words to rank.\n".repeat(20);
        for fixture in [
            "- Run the check:\n  <https://example.com>\nUse staging first.\n\n  ```sh\n  echo migration safeguards\n    ```\nFollowing paragraph stays prose.\n",
            "- Run the check:\nUse staging first.\n\n  ```sh\n  echo migration safeguards\n    ```\nFollowing paragraph stays prose.\n",
            "<!--\n\u{a0}```sh migration safeguards for the staging deployment\n-->\nAfter the comment.\n",
            "Run the migration safeguards first. ```sh echo migration safeguards\n",
        ] {
            let input = format!("{prefix}{fixture}");
            let r = TextCrusher::default().compress(&input, "migration safeguards", Some(0.05));
            assert_eq!(r.compressed, input, "fixture:\n{fixture}");
        }
    }

    /// Devin cases: fence text that can never start a segment (inside an ATX
    /// heading) and a thematic break followed by a two-space fence are not
    /// list fences, so the document still compresses.
    #[test]
    fn heading_code_span_and_thematic_break_still_compress() {
        let prefix = "Routine status line with enough words to rank.\n".repeat(20);
        for fixture in [
            "## Use ```bash```\nRun the deploy script after review.\n",
            "- - -\nDeployment example:\n  ```sh\n  echo deploy\n  ```\nAfter the example.\n",
            "* * *\nDeployment example:\n  ```sh\n  echo deploy\n  ```\nAfter the example.\n",
        ] {
            assert!(
                !has_fence_in_container(fixture),
                "false positive:\n{fixture}"
            );
            let input = format!("{prefix}{fixture}");
            let r = TextCrusher::default().compress(&input, "deploy", Some(0.5));
            assert!(
                r.compressed.len() < input.len(),
                "not compressed:\n{fixture}"
            );
        }
    }

    /// Devin cases: dropping a thematic break moves a fence into a list, and
    /// a mid-line split starts a quoted or listed fence. The output check
    /// keeps the input whenever selection changes fence structure.
    #[test]
    fn selection_that_changes_fence_context_keeps_input() {
        let prefix = "Routine status line with enough words to rank.\n".repeat(3);
        for fixture in [
            "Routine status line with enough words to rank.\nRoutine status line with enough words to rank.\n- Run the deployment check before continuing\n- - -\n  ```sh\n  echo deploy\n```\nVerify the deployment result after the command.",
            "The generated example uses this prefix. > ```shell-session\nRead the deployment notes before proceeding.",
            "The generated example uses this prefix. - ```shell-session\nRead the deployment notes before proceeding.",
        ] {
            let input = format!("{prefix}{fixture}");
            for ratio in [None, Some(0.3), Some(0.5)] {
                let out = TextCrusher::default().compress(&input, "", ratio).compressed;
                let in_blocks = fence_blocks(&input);
                assert!(
                    !has_fence_in_container(&out)
                        && fence_blocks(&out).iter().all(|b| in_blocks.contains(b)),
                    "fence context changed ({ratio:?}):\n{out}"
                );
            }
        }
    }

    /// Devin case: an autolink is not an HTML block, so a kept autolink right
    /// above a kept fence does not force a passthrough.
    #[test]
    fn autolink_above_fence_still_compresses() {
        let input = format!(
            "{}<https://example.com/deployment>\n\n```sh\necho deploy\n```",
            "Routine status line with enough words to rank.\n".repeat(4)
        );
        let out = TextCrusher::default().compress(&input, "", None).compressed;
        assert!(out.len() < input.len(), "not compressed:\n{out}");
        let in_blocks = fence_blocks(&input);
        assert!(fence_blocks(&out).iter().all(|b| in_blocks.contains(b)));
        assert!(html_block_start("<div class=\"x\">").is_some());
        assert!(html_block_start("</details>").is_some());
        assert!(html_block_start("<@U0123456789>").is_none());
        assert!(html_block_start("<https://example.com>").is_none());
    }

    /// Reviewer case: CJK prose takes the ICU path, which must keep a fenced
    /// example as one verbatim segment (indentation and repeated lines kept).
    #[test]
    fn cjk_document_keeps_fenced_example_verbatim() {
        let example = "~~~markdown\n- ```sh\n  run_service --port 8080\n  run_service --port 8080\n  ```\n~~~";
        let input = format!("{}{example}\n", "下面介绍如何配置服务。\n".repeat(20));
        for ratio in [1.0, 0.5, 0.2] {
            let out = TextCrusher::default().compress(&input, "run_service", Some(ratio));
            let blocks = fence_blocks(&out.compressed);
            assert!(
                blocks.iter().all(|b| b == example),
                "fenced example changed at ratio {ratio}:\n{}",
                out.compressed
            );
            if ratio == 1.0 {
                assert_eq!(blocks, vec![example]);
            }
        }
    }

    /// CommonMark oracle: for each fenced code block, its source text and
    /// whether it sits inside a list item or block quote.
    fn oracle_fences(text: &str) -> Vec<(String, bool)> {
        use pulldown_cmark::{CodeBlockKind, Event, Parser, Tag, TagEnd};
        let mut depth = 0usize;
        let mut out = Vec::new();
        for (event, range) in Parser::new(text).into_offset_iter() {
            match event {
                Event::Start(Tag::Item | Tag::BlockQuote(_)) => depth += 1,
                Event::End(TagEnd::Item | TagEnd::BlockQuote(_)) => depth -= 1,
                Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(_))) => {
                    out.push((text[range].trim_end_matches('\n').to_string(), depth > 0))
                }
                _ => {}
            }
        }
        out
    }

    /// A line of only U+00A0 is not a CommonMark blank line: it neither ends
    /// an HTML block nor ends a list item's paragraph.
    #[test]
    fn nbsp_only_line_is_not_a_blank_line() {
        let prose = "Routine status line with enough words to rank.\n".repeat(20);
        let example = "unique example text with important migration safeguards";
        let input = format!("{prose}<div>\n\u{a0}\n~~~text\n{example}\n~~~\n</div>\n");
        let out = TextCrusher::default().compress(&input, example, Some(0.05));
        assert!(oracle_fences(&input).is_empty());
        assert!(oracle_fences(&out.compressed).is_empty());

        let prose: String = (0..20)
            .map(|i| format!("Status line {i} reports routine progress on item {i}.\n"))
            .collect();
        let input = format!("{prose}- Item\n\u{a0}\nlazy text\n  ```sh\n  echo example\n  ```\n");
        assert!(oracle_fences(&input).iter().all(|(_, nested)| *nested));
        let out = TextCrusher::default().compress(&input, "echo example", Some(0.1));
        assert_eq!(out.compressed, input);
    }

    /// Generated CommonMark container/fence combinations checked against a
    /// real parser: every fence the parser places inside a list item or block
    /// quote must make the input pass through unchanged, and every fenced
    /// block in compressed output must be byte-identical to an input block.
    #[test]
    fn fences_match_commonmark_oracle() {
        let markers = [
            "- ", "* ", "+ ", "1. ", "100. ", "2) ", "-\t", "1.\t", "-   ", "1.     ", "- - ",
            "1. - ", "- 1. ", "- - - ", "> ", ">", "> - ", "- > ", "> > ", "- \t",
        ];
        let pads = [
            "", "  ", "   ", "    ", "     ", "      ", "\t", "> ", ">   ", "  > ",
        ];
        let fences = [
            ("```sh", "```"),
            ("~~~", "~~~"),
            ("````", "````"),
            ("```", "`````"),
        ];
        let prefix = format!(
            "{}\n",
            "Routine status line with enough words to rank.\n".repeat(20)
        );
        let mut container_cases = 0;
        let mut failures = Vec::new();
        for marker in markers {
            for pad in pads {
                for (open, close) in fences {
                    let closed = format!("{pad}{close}\nFollowing paragraph.\n");
                    for tail in [closed.as_str(), "", "Following paragraph.\n"] {
                        let body = format!("{pad}echo example\n{tail}");
                        for fixture in [
                            format!("{marker}{open}\n{body}"),
                            format!("{marker}Example\n{pad}{open}\n{body}"),
                            format!("{}\n{pad}{open}\n{body}", marker.trim_end()),
                        ] {
                            let input = format!("{prefix}{fixture}");
                            let in_fences = oracle_fences(&input);
                            let r =
                                TextCrusher::default().compress(&input, "echo example", Some(0.1));
                            if in_fences.iter().any(|(_, nested)| *nested) {
                                container_cases += 1;
                                if r.compressed != input {
                                    failures.push(fixture);
                                }
                                continue;
                            }
                            let in_blocks: HashSet<String> =
                                in_fences.into_iter().map(|(b, _)| b).collect();
                            if oracle_fences(&r.compressed)
                                .iter()
                                .any(|(b, _)| !in_blocks.contains(b))
                            {
                                failures.push(format!("TOPLEVEL {fixture}"));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            container_cases > 1000,
            "only {container_cases} container cases"
        );
        assert!(
            failures.is_empty(),
            "{} of the generated fixtures failed, e.g.:\n{}",
            failures.len(),
            failures
                .iter()
                .take(15)
                .map(|f| format!("{f:?}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}
