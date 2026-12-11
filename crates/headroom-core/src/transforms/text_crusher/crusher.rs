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
        if segments.len() < cfg.min_segments_for_crush {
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

/// Sentence/line segmentation, dispatched on content: ICU for CJK-bearing text,
/// the original ASCII splitter otherwise (byte-identical to before).
fn split_segments(text: &str) -> Vec<String> {
    if text.chars().any(is_cjk) {
        split_segments_icu(text)
    } else {
        split_segments_ascii(text)
    }
}

/// Leading indentation of `line` as (columns, bytes), expanding tabs to the
/// next 4-column tab stop as CommonMark does.
fn leading_indent(line: &str) -> (usize, usize) {
    let mut cols = 0;
    let mut bytes = 0;
    for b in line.bytes() {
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

/// If `line` starts a CommonMark list item (`- `, `* `, `+ `, or `1. ` / `1) `),
/// return the content column where nested blocks (such as indented code fences)
/// begin.
fn list_item_content_indent(line: &str) -> Option<usize> {
    let lead = line.bytes().take_while(|&b| b == b' ').count();
    let rest = &line[lead..];
    if rest.starts_with("- ") || rest.starts_with("* ") || rest.starts_with("+ ") {
        let after_marker = &rest[1..];
        let ws = after_marker.bytes().take_while(|&b| b == b' ').count();
        return Some(lead + 1 + ws);
    }
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits > 0 && digits <= 9 {
        let after_digits = &rest[digits..];
        if let Some(after_delim) = after_digits
            .strip_prefix(". ")
            .or_else(|| after_digits.strip_prefix(") "))
        {
            let extra_ws = after_delim.bytes().take_while(|&b| b == b' ').count();
            return Some(lead + digits + 2 + extra_ws);
        }
    }
    None
}

/// If `line` is a valid CommonMark backtick fence opener relative to
/// `container_indent` (at most `container_indent + 3` leading spaces, 3+
/// backticks, no backticks in the info string), return the backtick run length.
fn opening_backtick_fence_len(line: &str, container_indent: usize) -> Option<usize> {
    let (lead_cols, lead_bytes) = leading_indent(line);
    if lead_cols > container_indent + 3 {
        return None;
    }
    let rest = &line[lead_bytes..];
    let ticks = rest.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 {
        return None;
    }
    let info = &rest[ticks..];
    if info.contains('`') {
        return None;
    }
    Some(ticks)
}

/// True if `line` is a valid CommonMark closing backtick fence for an open
/// fence of length `open_len` inside `container_indent` (at most
/// `container_indent + 3` leading spaces, at least `open_len` backticks
/// followed only by whitespace).
fn is_closing_backtick_fence(line: &str, open_len: usize, container_indent: usize) -> bool {
    let (lead_cols, lead_bytes) = leading_indent(line);
    if lead_cols > container_indent + 3 {
        return false;
    }
    let rest = &line[lead_bytes..];
    let ticks = rest.bytes().take_while(|&b| b == b'`').count();
    ticks >= open_len && rest[ticks..].trim().is_empty()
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

/// Join `lines` verbatim, dropping trailing blank lines.
fn join_block(lines: &[&str]) -> String {
    let end = lines
        .iter()
        .rposition(|l| !l.trim().is_empty())
        .map_or(0, |i| i + 1);
    lines[..end].join("\n")
}

/// ASCII path: splits lines on `.`/`!`/`?` + whitespace while guarding against
/// abbreviations and numbered lists, and keeps Markdown code atomic so the
/// compressed output never unbalances a fence:
///
/// - A top-level backtick fence is one verbatim segment.
/// - A list that contains a fence is one verbatim segment (an atomic region)
///   from its first marker line to the point where the list has ended and no
///   fence is open. A list fence can close implicitly (by dedent or a sibling
///   item) and its indentation is relative to the marker, so no part of such
///   a list is valid Markdown on its own. When a fence closes implicitly, the
///   line that closed it joins the region too, so the region never ends with
///   a fence that a later retained line could continue.
fn split_segments_ascii(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut segs: Vec<String> = Vec::new();
    let mut open_fence: Option<(usize, usize)> = None; // (backtick_len, container_indent)
    let mut fence_buf: Vec<&str> = Vec::new();
    let mut list_indent: usize = 0;
    // (segment count, line index) where the current list began.
    let mut list_start: Option<(usize, usize)> = None;
    let mut region: Option<Vec<&str>> = None;
    let mut region_needs_exit_line = false;

    for (idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        let blank = trimmed.is_empty();
        let (lead_cols, _) = leading_indent(line);

        if let Some((open_len, container_indent)) = open_fence {
            // A nonblank line indented less than the list content column ends
            // the list item, which closes its fence (CommonMark).
            let exits_list = container_indent > 0 && !blank && lead_cols < container_indent;
            if !exits_list {
                match region.as_mut() {
                    Some(r) => r.push(line),
                    None => fence_buf.push(line),
                }
                if is_closing_backtick_fence(line, open_len, container_indent) {
                    open_fence = None;
                    if region.is_none() {
                        segs.push(fence_buf.join("\n"));
                        fence_buf.clear();
                    }
                }
                continue;
            }
            // Only list fences close implicitly, and they always sit in a region.
            open_fence = None;
            region_needs_exit_line = true;
        }

        if let Some(r) = region.as_mut() {
            if blank {
                r.push(line);
                continue;
            }
            let marker_col = list_item_content_indent(line);
            if lead_cols > 0 || marker_col.is_some() || region_needs_exit_line {
                r.push(line);
                region_needs_exit_line = false;
                if let Some(content_col) = marker_col {
                    list_indent = content_col;
                    open_fence = opening_backtick_fence_len(&line[content_col..], 0)
                        .map(|ticks| (ticks, content_col));
                } else if lead_cols < list_indent {
                    list_indent = 0;
                }
                if open_fence.is_none() {
                    open_fence =
                        opening_backtick_fence_len(line, list_indent).map(|t| (t, list_indent));
                }
                if list_indent == 0 && open_fence.is_none() {
                    segs.push(join_block(r));
                    region = None;
                    list_start = None;
                }
                continue;
            }
            // An unindented non-list line after a cleanly closed list: the region
            // ends here and the line is handled as ordinary content.
            segs.push(join_block(r));
            region = None;
            list_indent = 0;
            list_start = None;
        }

        if !blank {
            if let Some(content_col) = list_item_content_indent(line) {
                if list_indent == 0 || list_start.is_none() {
                    list_start = Some((segs.len(), idx));
                }
                list_indent = content_col;
            } else if lead_cols < list_indent {
                list_indent = 0;
                list_start = None;
            }
        }
        // A fence may open right after a list marker ("- ```sh") or on a line
        // inside the list item; either way the whole list becomes a region.
        let fence = match list_item_content_indent(line).filter(|_| !blank) {
            Some(content_col) => opening_backtick_fence_len(&line[content_col..], 0)
                .map(|ticks| (ticks, content_col)),
            None => None,
        }
        .or_else(|| opening_backtick_fence_len(line, list_indent).map(|t| (t, list_indent)));
        if let Some((ticks, container_indent)) = fence {
            open_fence = Some((ticks, container_indent));
            if container_indent > 0 {
                let (seg_at, line_at) = list_start.unwrap_or((segs.len(), idx));
                segs.truncate(seg_at);
                region = Some(lines[line_at..=idx].to_vec());
            } else {
                fence_buf.clear();
                fence_buf.push(line);
            }
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        // Keep valid ATX Markdown headings and pipe table rows intact.
        if is_atx_heading(trimmed) || (trimmed.starts_with('|') && trimmed.ends_with('|')) {
            segs.push(trimmed.to_string());
            continue;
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
    if let Some(r) = region {
        segs.push(join_block(&r));
    } else if open_fence.is_some() && !fence_buf.is_empty() {
        segs.push(fence_buf.join("\n"));
    }
    segs
}

/// CJK path: ICU/UAX#29 sentence boundaries per line, then the length fallback.
fn split_segments_icu(text: &str) -> Vec<String> {
    let seg = *SENTENCE_SEGMENTER;
    let mut out = Vec::new();
    for line in text.split('\n') {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut prev = 0usize;
        for b in seg.segment_str(trimmed) {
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
    }
    apply_length_fallback(out)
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
        let segs = split_segments_ascii("See e.g. the router. 1. First step works.");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0], "See e.g. the router.");
        assert_eq!(segs[1], "1. First step works.");

        // Sentence-ending years and terminal `etc.` must still split sentences.
        let years = split_segments_ascii("The rollout began in 2019. The migration ended in 2020. Tools like grep, sed, etc. Next sentence starts here.");
        assert_eq!(years.len(), 4);

        // Inline triple-backtick code span on its own line must NOT open a fence.
        let inline_span = "```sample implementation```\nSentence one. Sentence two.";
        let span_segs = split_segments_ascii(inline_span);
        assert_eq!(span_segs.len(), 3);

        // Inside a real fence, ```example is code, NOT a closing delimiter.
        let nested_text = "```md\n```example\nbody\n```\nAfter.";
        let nested_segs = split_segments_ascii(nested_text);
        assert_eq!(nested_segs.len(), 2);
        assert!(nested_segs[0].contains("body"));

        // Issue reference `#123` is prose, not a heading, so it still splits.
        let issue = split_segments_ascii("#123 closed the report. Follow-up tracked here.");
        assert_eq!(issue.len(), 2);

        // Nested Markdown numbered lists (`> 1.`, `- 1.`) stay intact.
        let nested_list =
            split_segments_ascii("> 1. Verify the deployment config.\n- 2. Restart workers.");
        assert_eq!(nested_list.len(), 2);
        assert_eq!(nested_list[0], "> 1. Verify the deployment config.");
        assert_eq!(nested_list[1], "- 2. Restart workers.");

        // Parenthetical continuation after `etc.` stays attached (including nested
        // Markdown links and ALL-CAPS conjunctions), while a new labeled instruction
        // `(optional) Restart...` splits cleanly.
        let paren = split_segments_ascii("Use tar, etc. (if installed) to unpack the archive.");
        assert_eq!(paren.len(), 1);
        let md_link =
            split_segments_ascii("Use tar, etc. (see [docs](https://example.com)) OR fall back.");
        assert_eq!(md_link.len(), 1);
        let labeled =
            split_segments_ascii("Install grep, sed, etc. (optional) Restart the service.");
        assert_eq!(labeled.len(), 2);
        assert_eq!(
            split_segments_ascii("Install grep, sed, etc. (optional) SSH into the server."),
            vec!["Install grep, sed, etc.", "(optional) SSH into the server."]
        );

        // Indented 4-space backticks inside a top-level fence are literal code, not a closer.
        let indented_closer = "```text\n    ```\n```\nThe service accepts local requests.";
        let ind_segs = split_segments_ascii(indented_closer);
        assert_eq!(ind_segs.len(), 2);
        assert_eq!(ind_segs[1], "The service accepts local requests.");

        // Fences inside a list item (content indent 2) allow 2–5 leading spaces;
        // the list holding the fence is one atomic region.
        let list_fence = "- Run this example:\n  ```sh\n  echo hi\n    ```\nAfter the list.";
        assert_eq!(
            split_segments_ascii(list_fence),
            vec![
                "- Run this example:\n  ```sh\n  echo hi\n    ```",
                "After the list."
            ]
        );

        // Company suffixes split before a new capitalized sentence, stay joined before lowercase.
        assert_eq!(
            split_segments_ascii("The contract went to Acme Inc. Delivery begins Monday.").len(),
            2
        );
        assert_eq!(
            split_segments_ascii("Acme Inc. announced the deal.").len(),
            1
        );
    }

    /// Every fenced block in `text`, verbatim from opener to closer (or to the
    /// line that implicitly closes it), parsed line by line with the same
    /// CommonMark subset the splitter targets but without its segmentation.
    fn fence_blocks(text: &str) -> Vec<String> {
        let mut blocks = Vec::new();
        let mut cur: Vec<&str> = Vec::new();
        let mut open: Option<(usize, usize)> = None;
        let mut list_indent = 0;
        for line in text.split('\n') {
            let blank = line.trim().is_empty();
            let (lead, _) = leading_indent(line);
            if let Some((len, cont)) = open {
                if !(cont > 0 && !blank && lead < cont) {
                    cur.push(line);
                    if is_closing_backtick_fence(line, len, cont) {
                        blocks.push(join_block(&cur));
                        cur.clear();
                        open = None;
                    }
                    continue;
                }
                blocks.push(join_block(&cur));
                cur.clear();
                open = None;
            }
            if blank {
                continue;
            }
            if let Some(col) = list_item_content_indent(line) {
                list_indent = col;
                if let Some(ticks) = opening_backtick_fence_len(&line[col..], 0) {
                    open = Some((ticks, col));
                    cur.push(line);
                    continue;
                }
            } else if lead < list_indent {
                list_indent = 0;
            }
            if let Some(ticks) = opening_backtick_fence_len(line, list_indent) {
                open = Some((ticks, list_indent));
                cur.push(line);
            }
        }
        if open.is_some() {
            blocks.push(join_block(&cur));
        }
        blocks
    }

    const LIST_EXIT: &str =
        "- Example\n\n    ```sh\n    echo inner\n\n```\necho outer\n```\n\nFollowing paragraph.";
    const TAB_BODY: &str = "- Example\n  ```sh\n\tdeploy_widget --fast\n  ```\nAfter the list.";
    const DEDENT_BOUNDARY: &str = "- Example\n  ```sh\n  echo shell_example\nNotes.\n  ```python\n  print(python_example)\n  ```";
    const INDENTED_LITERAL: &str = "1.   Example\n     ```sh\n     echo shell_example\n\n    ```\n```python\nprint(python_example)\n```";
    const SIBLING_FENCES: &str = "- ```sh\n  cmd_one\n- ```sh\n  cmd_two\n- ```sh\n  cmd_three\n- ```sh\n  cmd_four\n- ```sh\n  cmd_five\n- ```sh\n  cmd_six";

    /// Fence fixtures exercised by the balance property test.
    const FENCE_FIXTURES: &[&str] = &[
        LIST_EXIT,
        TAB_BODY,
        DEDENT_BOUNDARY,
        INDENTED_LITERAL,
        SIBLING_FENCES,
        "- Run this example:\n  ```sh\n  echo hi\n    ```\nAfter the list.",
        "- Run this example:\n  ```text\n  sample\n    ```\n\nNext paragraph.",
        "- Run this example:\n    ```text\n    sample\n    ```\n\nNext paragraph.",
        "- ```sh\n  echo example\n    ```\n\nFollowing paragraph.",
        "1. ```\n   echo example\n   ```\nFollowing paragraph.",
        "- Example\n  ```sh\n  deploy_widget --fast\n    ```\n\nThe deploy_widget command finishes the rollout safely.",
        "```text\n    ```\n```\nThe service accepts local requests.",
        "```md\n```example\nbody\n```\nAfter.",
        "```python\ndef compress(block):\n    return fold(block)\n```\nMore prose about caching.",
    ];

    #[test]
    fn outdented_top_level_fence_ends_list_fence() {
        assert_eq!(
            split_segments_ascii(LIST_EXIT),
            vec![
                "- Example\n\n    ```sh\n    echo inner\n\n```\necho outer\n```",
                "Following paragraph.",
            ]
        );
        let with_info = LIST_EXIT.replacen("```\necho outer", "```python\necho outer", 1);
        assert_eq!(
            split_segments_ascii(&with_info),
            vec![
                "- Example\n\n    ```sh\n    echo inner\n\n```python\necho outer\n```",
                "Following paragraph.",
            ]
        );
    }

    #[test]
    fn fence_opening_on_list_marker_line_is_atomic() {
        assert_eq!(
            split_segments_ascii("- ```sh\n  echo example\n    ```\n\nFollowing paragraph."),
            vec!["- ```sh\n  echo example\n    ```", "Following paragraph."]
        );
        assert_eq!(
            split_segments_ascii("1. ```\n   echo example\n   ```\nFollowing paragraph."),
            vec!["1. ```\n   echo example\n   ```", "Following paragraph."]
        );
    }

    #[test]
    fn kept_list_fence_keeps_its_marker() {
        let content = format!(
            "{}\n- Example\n  ```sh\n  deploy_widget --fast\n    ```\n\nThe deploy_widget command finishes the rollout safely.",
            doc(20)
        );
        let r = TextCrusher::default().compress(&content, "deploy_widget rollout", Some(0.3));
        assert!(
            r.compressed
                .contains("- Example\n  ```sh\n  deploy_widget --fast"),
            "fence kept without its list marker:\n{}",
            r.compressed
        );
        assert!(
            r.compressed
                .contains("The deploy_widget command finishes the rollout safely."),
            "{}",
            r.compressed
        );
    }

    #[test]
    fn tab_indented_code_stays_in_list_fence() {
        assert_eq!(
            split_segments_ascii(TAB_BODY),
            vec![
                "- Example\n  ```sh\n\tdeploy_widget --fast\n  ```",
                "After the list."
            ]
        );
    }

    #[test]
    fn dedent_boundary_travels_with_its_list_fence() {
        assert_eq!(
            split_segments_ascii(DEDENT_BOUNDARY),
            vec![
                "- Example\n  ```sh\n  echo shell_example\nNotes.",
                "  ```python\n  print(python_example)\n  ```",
            ]
        );
    }

    #[test]
    fn indented_backtick_literal_stays_verbatim_in_region() {
        assert_eq!(
            split_segments_ascii(INDENTED_LITERAL),
            vec![
                "1.   Example\n     ```sh\n     echo shell_example\n\n    ```",
                "```python\nprint(python_example)\n```",
            ]
        );
        let content = format!("{}\n{INDENTED_LITERAL}", doc(20));
        let r =
            TextCrusher::default().compress(&content, "shell_example python_example", Some(0.3));
        assert!(
            r.compressed
                .contains("\n    ```\n```python\nprint(python_example)\n```"),
            "indented literal lost its indentation or swallowed the next fence:\n{}",
            r.compressed
        );
    }

    #[test]
    fn sibling_list_fences_form_one_region() {
        assert_eq!(split_segments_ascii(SIBLING_FENCES), vec![SIBLING_FENCES]);
    }

    #[test]
    fn compressed_output_never_unbalances_fences() {
        for fixture in FENCE_FIXTURES {
            let input_blocks: HashSet<String> = fence_blocks(fixture).into_iter().collect();
            for content in [
                format!("{}\n{fixture}", doc(15)),
                format!("{fixture}\n{}", doc(15)),
                format!("{}\n{fixture}\n{}", doc(8), doc(8)),
            ] {
                for query in [
                    "",
                    "echo shell_example python_example deploy_widget cmd_one",
                ] {
                    for ratio in [0.1, 0.3, 0.5, 0.8] {
                        let out = TextCrusher::default().compress(&content, query, Some(ratio));
                        for block in fence_blocks(&out.compressed) {
                            assert!(
                                input_blocks.contains(&block),
                                "fence block not in input (ratio {ratio}, query {query:?}):\n{block}\n--- output ---\n{}",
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
            split_segments_ascii(
                "Use tar, etc. (if installed) OR, failing that, unzip the archive."
            ),
            vec!["Use tar, etc. (if installed) OR, failing that, unzip the archive."]
        );
    }
}
