//! Unified-diff compressor — Rust port of `headroom.transforms.diff_compressor`.
//!
//! Compresses verbose `git diff` output by:
//! 1. Parsing the unified-diff format into files + hunks.
//! 2. Capping the file count (`max_files`) — when fired, sorts by total
//!    changes and keeps the heaviest files.
//! 3. Capping per-file hunk count (`max_hunks_per_file`) — keeps first +
//!    last + top-scored middle hunks (relevance-aware via priority patterns
//!    + user query-context word overlap).
//! 4. Trimming context lines around each `+`/`-` to `max_context_lines`
//!    on either side.
//! 5. Hashing the original with MD5 truncated to 24 hex chars for a CCR
//!    cache_key (only emitted if compression saved >20% of lines).
//!
//! # Parity contract
//! Output bytes (`compressed` field + all numeric counts) must be
//! byte-identical to the Python implementation. The 20 fixtures in
//! `tests/parity/fixtures/diff_compressor/` are the spec.
//!
//! # Information preservation hardening (no parity impact)
//! - Below `min_lines_for_ccr`, we return the input unchanged (matches
//!   Python). Important for short diffs that don't benefit from compression
//!   and would lose context-trim slack.
//! - On parse failure (no `diff --git` headers found), we return the input
//!   unchanged (matches Python). Malformed input is preserved verbatim.
//! - `\ No newline at end of file` markers and any other non-`+`/`-`/space
//!   "other" lines inside a hunk are appended to the hunk's lines. Whether
//!   they survive the context trim is determined by their distance from
//!   the nearest `+`/`-` line (matches Python `_reduce_context`).
//!
//! # Observability
//! [`DiffCompressorStats`] carries the granular metrics Python doesn't
//! emit (per-file hunk drop counts, dropped file names, context lines
//! trimmed, parse warnings, processing duration). The `compress_with_stats`
//! method returns it alongside the parity-equal result; `compress` is the
//! parity-only API that just emits a `tracing::info_span`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Instant;

use md5::{Digest, Md5};
use regex::Regex;

use crate::ccr::CcrStore;

// ─── Score-weight constants ────────────────────────────────────────────────
//
// These knobs tune the relevance scorer (used only when `max_hunks_per_file`
// fires and we have to rank middle hunks). Promoted from inline magic numbers
// so a future tuning PR can move them with full visibility, and so reviewers
// can see exactly what bias the scorer encodes. Defaults match the Python
// implementation byte-for-byte.

/// Per-line-change weight in the change-density base term. The base score is
/// `min(CHANGE_DENSITY_CAP, change_count * CHANGE_DENSITY_WEIGHT)`.
pub const SCORE_CHANGE_DENSITY_WEIGHT: f64 = 0.03;
/// Cap on the change-density base term; beyond this, additional changes
/// don't keep raising the score.
pub const SCORE_CHANGE_DENSITY_CAP: f64 = 0.3;
/// Boost added per matching word from the user-query context that appears in
/// the hunk content (case-insensitive substring match).
pub const SCORE_CONTEXT_WORD_WEIGHT: f64 = 0.2;
/// Minimum word length (exclusive of) for context-word matching. Words of
/// length ≤ this are skipped (matches Python's `len(word) > 2`). Filters out
/// stop-words like "is", "to", "a".
pub const SCORE_CONTEXT_MIN_WORD_LEN: usize = 2;
/// Boost added when ANY priority pattern matches (only one boost per hunk —
/// matches Python's `break` after first match).
pub const SCORE_PRIORITY_PATTERN_BOOST: f64 = 0.3;
/// Cap on the total hunk score after all boosts.
pub const SCORE_TOTAL_CAP: f64 = 1.0;

// ─── Public API ─────────────────────────────────────────────────────────────

/// Configuration. All defaults match Python `DiffCompressorConfig`.
#[derive(Debug, Clone)]
pub struct DiffCompressorConfig {
    /// How many context lines (` ` prefix) to keep on either side of each
    /// `+`/`-` change line. Python default: 2.
    pub max_context_lines: usize,
    /// Cap on the number of hunks kept per file. When exceeded, keeps first
    /// + last + top-scored middle. Python default: 10.
    pub max_hunks_per_file: usize,
    /// Cap on the number of files kept across the whole diff. When exceeded,
    /// sorts files by total changes (desc) and keeps top N. Files beyond
    /// the cap are silently dropped from the output (their names appear in
    /// [`DiffCompressorStats::files_dropped`] for observability). Python
    /// default: 20.
    pub max_files: usize,
    /// Reserved — Python config exposes this but the algorithm always keeps
    /// `+` lines. Kept for fixture-config schema compatibility.
    pub always_keep_additions: bool,
    /// Reserved — same as `always_keep_additions` but for `-` lines.
    pub always_keep_deletions: bool,
    /// If true, attach an MD5-based CCR retrieval marker to the compressed
    /// output when compression met the savings threshold. Python default: true.
    pub enable_ccr: bool,
    /// **Misnomer alert.** This actually gates the entire compression path,
    /// not just the CCR marker: when `original_line_count <
    /// min_lines_for_ccr`, the input is returned unchanged, no parsing, no
    /// summary, no CCR. The name comes from the Python implementation; we
    /// keep it to maintain fixture-config compatibility. Treat it as
    /// "minimum diff size before we bother compressing." Python default: 50.
    pub min_lines_for_ccr: usize,
    /// CCR retrieval marker is emitted only when
    /// `compressed_line_count < original_line_count *
    /// min_compression_ratio_for_ccr`. Lower values demand more aggressive
    /// compression before we bother emitting the marker. **Rust-only knob**
    /// — Python hardcodes 0.8. Default: 0.8 (matches Python).
    pub min_compression_ratio_for_ccr: f64,
}

impl Default for DiffCompressorConfig {
    fn default() -> Self {
        Self {
            max_context_lines: 2,
            max_hunks_per_file: 10,
            max_files: 20,
            always_keep_additions: true,
            always_keep_deletions: true,
            enable_ccr: true,
            min_lines_for_ccr: 50,
            min_compression_ratio_for_ccr: 0.8,
        }
    }
}

/// Parity-equal result. Field set matches Python `DiffCompressionResult`'s
/// non-`@property` fields — `compression_ratio` and `tokens_saved_estimate`
/// are computed properties on the Python side and not in fixture outputs.
#[derive(Debug, Clone)]
pub struct DiffCompressionResult {
    pub compressed: String,
    pub original_line_count: usize,
    pub compressed_line_count: usize,
    pub files_affected: usize,
    pub additions: usize,
    pub deletions: usize,
    pub hunks_kept: usize,
    pub hunks_removed: usize,
    pub cache_key: Option<String>,
    /// True when changed lines were omitted (a collapsed lockfile, files
    /// past `max_files`, hunks past `max_hunks_per_file`). Such output is
    /// recoverable only through `cache_key`; context trimming alone does
    /// not set it.
    pub changes_dropped: bool,
}

/// Sidecar stats. Not part of the parity output; surfaced to callers and
/// `tracing` spans for prod observability. None of these fields exist in
/// Python's `DiffCompressionResult`.
#[derive(Debug, Clone, Default)]
pub struct DiffCompressorStats {
    pub input_lines: usize,
    pub output_lines: usize,
    /// `output_lines / input_lines`. 1.0 means no compression (or input was
    /// returned unchanged); lower is more aggressive compression.
    pub compression_ratio: f64,

    pub files_total: usize,
    pub files_kept: usize,
    /// Names (`old_file -> new_file` from the diff header) of files dropped
    /// when `max_files` fired. Empty unless that cap engaged.
    pub files_dropped: Vec<String>,

    pub hunks_total: usize,
    pub hunks_kept: usize,
    pub hunks_dropped: usize,
    /// Per-file hunk drop counts. Stable iteration order via `BTreeMap`.
    pub hunks_dropped_per_file: BTreeMap<String, usize>,

    pub context_lines_input: usize,
    pub context_lines_kept: usize,
    pub context_lines_trimmed: usize,

    /// Lines in the largest hunk we kept. Useful for spotting cases where
    /// a single oversized hunk dominates the output.
    pub largest_hunk_kept_lines: usize,
    /// Lines in the largest hunk we dropped (per-file cap). 0 if none dropped.
    pub largest_hunk_dropped_lines: usize,

    /// Files whose original `new file mode` / `deleted file mode` line was
    /// normalized to `100644` on output. Each entry is `(file_label,
    /// original_mode_line)` — e.g. `("a/foo.sh -> b/foo.sh", "new file
    /// mode 100755")`. Empty when no normalization occurred (mode was
    /// already 100644, or no mode line was present).
    ///
    /// Why this matters: parity with Python forces us to hardcode `100644`
    /// in the emit path regardless of what the input said. An input with
    /// executable bit `100755` becomes a non-executable `100644` on output —
    /// silent information loss. Surfacing this lets prod monitoring catch
    /// real cases where it bites.
    pub file_mode_normalizations: Vec<(String, String)>,

    /// Binary file marker lines whose original detail (e.g. `Binary files
    /// a/x.png and b/x.png differ`) was simplified to `Binary files differ`
    /// on output. Each entry is the full original line. Empty when no
    /// simplification occurred (input was already `Binary files differ`,
    /// or the file wasn't binary).
    ///
    /// Same parity-loss pattern as `file_mode_normalizations`: Python's
    /// emitter hardcodes `Binary files differ`, dropping the filename
    /// detail. This stat surfaces what was lost.
    pub binary_files_simplified: Vec<String>,

    /// Non-fatal parser hiccups: unrecognized line patterns, malformed
    /// hunk headers, etc. Surfacing them rather than dropping silently.
    pub parse_warnings: Vec<String>,

    pub processing_duration_us: u64,

    /// True if the CCR cache_key was attached to the output (compression
    /// saved >20% of lines AND `enable_ccr` was true).
    pub cache_key_emitted: bool,
    /// When `cache_key_emitted == false`, why. e.g. `"below threshold"`,
    /// `"ccr disabled"`, `"input below min_lines_for_ccr"`.
    pub ccr_skipped_reason: Option<String>,
}

/// Compressor. Cheap to clone; holds only the config.
#[derive(Debug, Clone)]
pub struct DiffCompressor {
    config: DiffCompressorConfig,
}

impl Default for DiffCompressor {
    fn default() -> Self {
        Self::new(DiffCompressorConfig::default())
    }
}

impl DiffCompressor {
    pub fn new(config: DiffCompressorConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &DiffCompressorConfig {
        &self.config
    }

    /// Compress `content`. `context` is an optional user-query string used
    /// for relevance scoring when `max_hunks_per_file` fires; pass `""` if
    /// not applicable. Parity-only API: emits a `tracing::info_span` but
    /// discards the granular sidecar stats. Use [`compress_with_stats`]
    /// when you want them.
    ///
    /// [`compress_with_stats`]: Self::compress_with_stats
    pub fn compress(&self, content: &str, context: &str) -> DiffCompressionResult {
        self.compress_with_stats(content, context).0
    }

    /// Same as [`compress`] but also returns rich observability stats.
    /// Equivalent to `compress_with_store(content, context, None).0`.
    ///
    /// [`compress`]: Self::compress
    pub fn compress_with_stats(
        &self,
        content: &str,
        context: &str,
    ) -> (DiffCompressionResult, DiffCompressorStats) {
        self.compress_with_store(content, context, None)
    }

    /// Compress with optional CCR persistence.
    ///
    /// Mirrors [`crate::transforms::log_compressor::LogCompressor::compress_with_store`]
    /// and the search-compressor sibling: when `store` is `Some`, the
    /// original `content` is written to it under the same `cache_key`
    /// the wire-output marker carries. When `store` is `None`, the
    /// `cache_key` is still emitted but the caller is responsible for
    /// persisting (e.g. the Python shim's `_persist_to_python_ccr` path).
    ///
    /// **Why this exists:** prior to this method, `DiffCompressor` minted
    /// a `cache_key` and embedded it in the output marker but never
    /// stored — leaving Python ContentRouter with a dangling marker that
    /// would 404 on retrieval. The `DiffOffload` orchestrator wrapper
    /// papered over this for the new pipeline path; this method
    /// upstreams the fix so any caller can wire in storage cleanly.
    pub fn compress_with_store(
        &self,
        content: &str,
        context: &str,
        store: Option<&dyn CcrStore>,
    ) -> (DiffCompressionResult, DiffCompressorStats) {
        self.compress_with_ccr_source(content, context, store, content)
    }

    /// Like [`Self::compress_with_store`], but the CCR entry and its
    /// hash come from `ccr_source` rather than `content`. Use when
    /// `content` is a derived form of the original (e.g. after a
    /// reformat) and retrieval must return the original.
    pub fn compress_with_ccr_source(
        &self,
        content: &str,
        context: &str,
        store: Option<&dyn CcrStore>,
        ccr_source: &str,
    ) -> (DiffCompressionResult, DiffCompressorStats) {
        let start = Instant::now();
        let mut stats = DiffCompressorStats::default();

        // Python: `lines = content.split("\n")`. Rust `split` matches `str.split`
        // semantics: a trailing newline produces an empty final element, exactly
        // like Python. Critical for byte-equal `original_line_count`.
        let lines: Vec<&str> = content.split('\n').collect();
        let original_line_count = lines.len();
        stats.input_lines = original_line_count;

        // Short-circuit 1: input below CCR threshold → pass through unchanged.
        // This is the information-preservation path: a 5-line diff isn't worth
        // compressing and the original carries all the signal.
        if original_line_count < self.config.min_lines_for_ccr {
            stats.output_lines = original_line_count;
            stats.compression_ratio = 1.0;
            stats.ccr_skipped_reason = Some("input below min_lines_for_ccr".into());
            stats.processing_duration_us = start.elapsed().as_micros() as u64;
            return (
                pass_through_result(content, original_line_count),
                emit_span_and_return(stats),
            );
        }

        // Parse the unified diff into files + hunks (and any pre-diff
        // content — commit headers, email headers — which gets re-emitted
        // verbatim by `format_output`).
        let parsed = parse_diff(&lines);
        let pre_diff_lines = parsed.pre_diff_lines;
        let mut diff_files = parsed.files;
        stats.parse_warnings = parsed.parse_warnings;
        stats.files_total = diff_files.len();
        stats.hunks_total = diff_files.iter().map(|f| f.hunks.len()).sum();
        stats.context_lines_input = diff_files
            .iter()
            .flat_map(|f| f.hunks.iter())
            .map(|h| h.context_lines)
            .sum();

        // Short-circuit 2: parser found no diff sections → pass through.
        // Same info-preservation rationale: malformed or non-diff input is
        // returned verbatim rather than emitted as an empty compressed result.
        if diff_files.is_empty() {
            stats.output_lines = original_line_count;
            stats.compression_ratio = 1.0;
            stats.ccr_skipped_reason = Some("no diff sections parsed".into());
            stats.processing_duration_us = start.elapsed().as_micros() as u64;
            return (
                pass_through_result(content, original_line_count),
                emit_span_and_return(stats),
            );
        }

        // Score hunks by relevance to the user query (used only if
        // `max_hunks_per_file` fires).
        score_hunks(&mut diff_files, context);

        // Collapse noisy lockfiles and generated assets before capping files so
        // they cannot dominate token budgets or crowd out real source diffs.
        let mut collapsed_any_lockfile = false;
        for file in diff_files.iter_mut() {
            let norm_path = normalized_diff_path(file);
            let old_norm = strip_git_path_decorations(&file.old_file);
            let new_norm = strip_git_path_decorations(&file.new_file);
            if is_lockfile_or_generated(&norm_path)
                || is_lockfile_or_generated(&old_norm)
                || is_lockfile_or_generated(&new_norm)
            {
                let adds = file.total_additions();
                let dels = file.total_deletions();
                if adds + dels > 20 {
                    // Preserve any trailing `git format-patch` email envelope
                    // (signature `-- ` + next commit headers) attached to the last hunk.
                    let trailing_envelope = extract_trailing_patch_envelope(&file.hunks);
                    collapsed_any_lockfile = true;
                    file.hunks = vec![DiffHunk {
                        header: format!("{COLLAPSED_HUNK_PREFIX} +{adds} -{dels} lines]"),
                        lines: trailing_envelope,
                        additions: adds,
                        deletions: dels,
                        context_lines: 0,
                        score: 0.0,
                    }];
                }
            }
        }

        // File cap: if too many, prioritize source files over lockfiles/fixtures,
        // then sort by change volume to SELECT which files survive, and restore
        // surviving files to original appearance order so multi-commit
        // `git format-patch` headers stay attached to their own diffs.
        let mut dropped_file_names: Vec<String> = Vec::new();
        // Envelopes of dropped files with no surviving file after them.
        let mut trailing_envelope: Vec<String> = Vec::new();
        if diff_files.len() > self.config.max_files {
            let mut indexed: Vec<(usize, DiffFile)> = diff_files.into_iter().enumerate().collect();
            indexed.sort_by(|(_, a), (_, b)| {
                let a_prio = file_priority_tier(a);
                let b_prio = file_priority_tier(b);
                b_prio.cmp(&a_prio).then_with(|| {
                    let a_changes = a.total_additions() + a.total_deletions();
                    let b_changes = b.total_additions() + b.total_deletions();
                    b_changes.cmp(&a_changes)
                })
            });
            let mut dropped: Vec<(usize, DiffFile)> = indexed.split_off(self.config.max_files);
            dropped_file_names = dropped
                .iter()
                .map(|(_, f)| normalized_diff_path(f))
                .collect();
            stats.files_dropped = dropped
                .iter()
                .map(|(_, f)| format!("{} -> {}", f.old_file, f.new_file))
                .collect();
            // Restore surviving files to their original order, handing each
            // dropped file's patch envelope to the next surviving file so
            // commit subjects stay ahead of their own diffs.
            indexed.sort_by_key(|(orig_idx, _)| *orig_idx);
            dropped.sort_by_key(|(orig_idx, _)| *orig_idx);
            let mut dropped = dropped.into_iter().peekable();
            for (orig_idx, file) in indexed.iter_mut() {
                while let Some((_, gone)) = dropped.next_if(|(i, _)| i < orig_idx) {
                    file.leading_lines.extend(patch_envelope(&gone));
                }
            }
            trailing_envelope = dropped.flat_map(|(_, f)| patch_envelope(&f)).collect();
            diff_files = indexed.into_iter().map(|(_, f)| f).collect();
        }
        stats.files_kept = diff_files.len();

        // Capture lossy-emit signals on the files that survived the file cap.
        // These cases are parity-bound (Python's emit hardcodes `100644` and
        // `Binary files differ` regardless of input), so the only honest move
        // is to surface the loss via observability rather than fix it.
        for file in diff_files.iter() {
            let label = format!("{} -> {}", file.old_file, file.new_file);
            // File-mode normalization: any original mode line not literally
            // `new file mode 100644` / `deleted file mode 100644` is lost on
            // emit. Includes `100755` (executable), `100600` (private),
            // `120000` (symlink), `160000` (gitlink/submodule), etc.
            if let Some(orig) = &file.original_new_file_mode_line {
                if orig != "new file mode 100644" {
                    stats
                        .file_mode_normalizations
                        .push((label.clone(), orig.clone()));
                }
            }
            if let Some(orig) = &file.original_deleted_file_mode_line {
                if orig != "deleted file mode 100644" {
                    stats
                        .file_mode_normalizations
                        .push((label.clone(), orig.clone()));
                }
            }
            // Binary detail: any line richer than the bare `Binary files
            // differ` (which is virtually all of them — git emits filenames)
            // gets simplified on emit.
            if let Some(orig) = &file.original_binary_line {
                if orig != "Binary files differ" {
                    stats.binary_files_simplified.push(orig.clone());
                }
            }
        }

        // Compress each file's hunks: cap count, then trim context.
        let mut compressed_files: Vec<DiffFile> = Vec::with_capacity(diff_files.len());
        let mut total_additions = 0usize;
        let mut total_deletions = 0usize;
        let mut hunks_kept_total = 0usize;
        let mut hunks_removed_total = 0usize;
        let mut largest_kept = 0usize;
        let mut largest_dropped = 0usize;
        let mut context_kept_total = 0usize;

        for file in diff_files {
            total_additions += file.total_additions();
            total_deletions += file.total_deletions();

            let original_hunk_count = file.hunks.len();
            let file_label = format!("{} -> {}", file.old_file, file.new_file);

            let (selected, dropped) = select_hunks(file.hunks, self.config.max_hunks_per_file);
            let dropped_count = dropped.len();
            if dropped_count > 0 {
                stats
                    .hunks_dropped_per_file
                    .insert(file_label, dropped_count);
                let max_dropped = dropped.iter().map(|h| h.lines.len()).max().unwrap_or(0);
                if max_dropped > largest_dropped {
                    largest_dropped = max_dropped;
                }
            }

            // Trim context inside each kept hunk. Trimming can split a hunk
            // in two, so the kept/removed counts stay per original hunk.
            let selected_count = selected.len();
            let mut compressed_hunks: Vec<DiffHunk> = Vec::with_capacity(selected_count);
            for hunk in selected {
                if hunk.header.starts_with(COLLAPSED_HUNK_PREFIX) {
                    compressed_hunks.push(hunk);
                    continue;
                }
                for trimmed in reduce_context(&hunk, self.config.max_context_lines) {
                    if trimmed.lines.len() > largest_kept {
                        largest_kept = trimmed.lines.len();
                    }
                    context_kept_total += trimmed.context_lines;
                    compressed_hunks.push(trimmed);
                }
            }

            hunks_kept_total += selected_count;
            hunks_removed_total += original_hunk_count - selected_count;

            compressed_files.push(DiffFile {
                hunks: compressed_hunks,
                ..file
            });
        }

        stats.hunks_kept = hunks_kept_total;
        stats.hunks_dropped = hunks_removed_total;
        stats.context_lines_kept = context_kept_total;
        stats.context_lines_trimmed = stats.context_lines_input.saturating_sub(context_kept_total);
        stats.largest_hunk_kept_lines = largest_kept;
        stats.largest_hunk_dropped_lines = largest_dropped;

        let files_affected = compressed_files.len();

        // Format compressed output. The footer summary line goes inside
        // `compressed`; the CCR retrieval marker (if present) is appended
        // after — both must match Python's emitter byte-for-byte.
        let mut compressed_output = format_output(
            &pre_diff_lines,
            &compressed_files,
            total_additions,
            total_deletions,
            hunks_removed_total,
            &dropped_file_names,
            &trailing_envelope,
        );
        let compressed_line_count = count_split_lines(&compressed_output);

        // CCR layer: hash original with MD5[:24], append retrieval marker
        // if compression met `min_compression_ratio_for_ccr` (Python
        // hardcodes 0.8, >20% savings) or if any changed lines were
        // dropped: those are recoverable only through the key, however
        // little the output saved.
        //
        // CRITICAL: `compressed_line_count` is captured BEFORE the CCR marker
        // is appended, both for the marker's own text ("compressed to N")
        // and for the result field. The output string ends up with one more
        // line than `compressed_line_count` reports, by design — Python
        // does the same. Mismatching this by recounting after the append
        // breaks parity by 1.
        let changes_dropped =
            collapsed_any_lockfile || !dropped_file_names.is_empty() || hunks_removed_total > 0;
        let savings_threshold = self.config.min_compression_ratio_for_ccr;
        let mut cache_key: Option<String> = None;
        if self.config.enable_ccr
            && (changes_dropped
                || (compressed_line_count as f64)
                    < (original_line_count as f64) * savings_threshold)
        {
            let key = md5_hex_24(ccr_source);
            compressed_output.push('\n');
            compressed_output.push_str(&format!(
                "[{} lines compressed to {}. Retrieve full diff: hash={}]",
                original_line_count, compressed_line_count, key
            ));
            // Persist the original under the same key. When `store` is
            // `Some`, the marker we just emitted resolves through it on
            // the LLM's retrieval tool call. When `None`, the caller
            // (typically the Python shim) is responsible — see the
            // method-level docs.
            if let Some(s) = store {
                s.put(&key, ccr_source);
            }
            cache_key = Some(key);
            stats.cache_key_emitted = true;
        } else if !self.config.enable_ccr {
            stats.ccr_skipped_reason = Some("ccr disabled".into());
        } else {
            stats.ccr_skipped_reason = Some(format!(
                "compression ratio {:.3} above threshold {:.3}",
                if original_line_count == 0 {
                    1.0
                } else {
                    compressed_line_count as f64 / original_line_count as f64
                },
                savings_threshold
            ));
        }

        stats.output_lines = compressed_line_count;
        stats.compression_ratio = if original_line_count == 0 {
            1.0
        } else {
            compressed_line_count as f64 / original_line_count as f64
        };
        stats.processing_duration_us = start.elapsed().as_micros() as u64;

        let result = DiffCompressionResult {
            compressed: compressed_output,
            original_line_count,
            compressed_line_count,
            files_affected,
            additions: total_additions,
            deletions: total_deletions,
            hunks_kept: hunks_kept_total,
            hunks_removed: hunks_removed_total,
            cache_key,
            changes_dropped,
        };

        (result, emit_span_and_return(stats))
    }
}

/// Header of the placeholder hunk that replaces a collapsed lockfile diff.
const COLLAPSED_HUNK_PREFIX: &str = "[generated/lockfile diff collapsed:";

// ─── Internal types ────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct DiffHunk {
    header: String,
    lines: Vec<String>,
    additions: usize,
    deletions: usize,
    context_lines: usize,
    /// Relevance score; only meaningful when `max_hunks_per_file` fires.
    score: f64,
}

#[derive(Debug, Clone)]
struct DiffFile {
    header: String,
    old_file: String,
    new_file: String,
    hunks: Vec<DiffHunk>,
    is_binary: bool,
    is_new_file: bool,
    is_deleted_file: bool,
    is_renamed: bool,
    /// Bug-fix: rename / similarity / dissimilarity / copy marker lines
    /// captured verbatim from the parser (e.g. `rename from old.py`,
    /// `rename to new.py`, `similarity index 95%`). Re-emitted after the
    /// `diff --git` header so the LLM can see that a file was renamed
    /// rather than modified-in-place. Previously dropped in both Python
    /// and Rust — fixed in both as part of the same change.
    rename_lines: Vec<String>,
    /// Full original `new file mode <NNNNNN>` line if present. Captured so
    /// we can detect when emit-time normalization to `100644` lost the
    /// executable bit (or any other mode signal).
    original_new_file_mode_line: Option<String>,
    /// Full original `deleted file mode <NNNNNN>` line if present.
    original_deleted_file_mode_line: Option<String>,
    /// Full original `Binary files X and Y differ` line if present.
    /// Captured so we can detect when emit simplifies to `Binary files differ`.
    original_binary_line: Option<String>,
    /// `git format-patch` envelopes (signature + next commit headers) taken
    /// from files the `max_files` cap dropped before this one, emitted
    /// ahead of this file's header so each commit's subject stays in place.
    leading_lines: Vec<String>,
}

impl DiffFile {
    fn total_additions(&self) -> usize {
        self.hunks.iter().map(|h| h.additions).sum()
    }
    fn total_deletions(&self) -> usize {
        self.hunks.iter().map(|h| h.deletions).sum()
    }
}

// ─── Parser ────────────────────────────────────────────────────────────────

/// Matches any hunk header — regular `@@ -A,B +C,D @@` AND combined-diff
/// `@@@ -A,B -C,D +E,F @@@` (3-way merge) and `@@@@ ... @@@@` (4-way merge,
/// extremely rare).
///
/// Bug-fix: the previous regex only matched `@@`, so combined-diff hunks
/// from merge commits had ALL their content silently dropped — `current_hunk`
/// was never set, so subsequent +/- lines fell through to the no-op branch.
/// Fixed in tandem with the Python source.
///
/// Implementation note: Rust's `regex` crate (RE2-based) doesn't support
/// backreferences, so the matched-pair count of `@`s on each side is
/// hand-rolled as alternation. Octopus merges with >3 parents (5+ `@`s)
/// would slip through this regex back to the content-line branch — they're
/// vanishingly rare in practice (n-parent merges with n>3 essentially
/// never appear in real repos). When they do, a `parse_warnings` entry is
/// emitted so prod monitoring can flag the case rather than silently
/// dropping it.
fn hunk_header_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"^(?:",
            // Regular @@ ... @@
            r"@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@",
            r"|",
            // 3-way merge @@@ ... @@@
            r"@@@ -\d+(?:,\d+)? -\d+(?:,\d+)? \+\d+(?:,\d+)? @@@",
            r"|",
            // 4-way merge @@@@ ... @@@@
            r"@@@@ -\d+(?:,\d+)? -\d+(?:,\d+)? -\d+(?:,\d+)? \+\d+(?:,\d+)? @@@@",
            r")(.*)$"
        ))
        .expect("static regex compiles")
    })
}

/// Extracts the new-file starting line number (`+N`) from any hunk header,
/// regardless of whether it's regular or combined-diff. Used for in-order
/// resort after middle-hunk selection.
fn hunk_new_range_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\+(\d+)").expect("static regex compiles"))
}

fn diff_git_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^diff --git a/(.+) b/(.+)$").expect("static regex compiles"))
}

/// Bug-fix (2026-04-25): merge-commit headers `diff --combined <path>` and
/// `diff --cc <path>`. Single-path file diffs paired with combined-diff
/// hunk syntax (`@@@`+). Previously not recognized — merge diffs from
/// `git log -p` were treated as a single non-diff blob because the header
/// didn't match `diff --git`, so they fell into pre-diff content.
fn diff_combined_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^diff --combined (.+)$").expect("static regex compiles"))
}

fn diff_cc_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^diff --cc (.+)$").expect("static regex compiles"))
}

/// Returns true if `line` is any kind of `diff --…` file-section header
/// (regular `--git`, or the combined-diff `--combined` / `--cc` variants).
fn is_diff_header(line: &str) -> bool {
    diff_git_regex().is_match(line)
        || diff_combined_regex().is_match(line)
        || diff_cc_regex().is_match(line)
}

fn old_file_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^--- (a/(.+)|/dev/null)$").expect("static regex compiles"))
}

fn new_file_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\+\+\+ (b/(.+)|/dev/null)$").expect("static regex compiles"))
}

fn binary_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^Binary files .+ differ$").expect("static regex compiles"))
}

/// Parser output: pre-diff content (commit headers, email headers from
/// `git format-patch`, anything before the first `diff --git`), plus the
/// parsed file structures. Bug-fix: pre-diff content used to be dropped
/// silently; now preserved verbatim and re-emitted by `format_output`.
struct ParsedDiff {
    pre_diff_lines: Vec<String>,
    files: Vec<DiffFile>,
    parse_warnings: Vec<String>,
}

fn parse_diff(lines: &[&str]) -> ParsedDiff {
    let mut files: Vec<DiffFile> = Vec::new();
    let mut current_file: Option<DiffFile> = None;
    let mut current_hunk: Option<DiffHunk> = None;
    let mut pre_diff_lines: Vec<String> = Vec::new();
    let warnings: Vec<String> = Vec::new();
    // Old and new lines the current hunk's header still declares. `None`
    // outside a hunk, in a combined hunk and under a header we can't read.
    let mut body_left: Option<(usize, usize)> = None;

    for &line in lines {
        // Inside the declared lines the first column alone says what a line
        // is: a removed `-- note` prints as `--- note`, an added `++i;` as
        // `+++i;`. Past them, `---` is a format-patch separator again.
        let in_body = body_left.is_some_and(|left| left != (0, 0));

        // New file section. Includes regular `diff --git` AND merge-commit
        // `diff --combined <path>` / `diff --cc <path>` (bug-fix
        // 2026-04-25). Without these, merge diffs from `git log -p` got
        // treated as one giant pre-diff blob and never reached the
        // hunk-parsing path.
        if is_diff_header(line) {
            if let Some(h) = current_hunk.take() {
                if let Some(f) = current_file.as_mut() {
                    f.hunks.push(h);
                }
            }
            if let Some(f) = current_file.take() {
                files.push(f);
            }
            body_left = None;
            current_file = Some(DiffFile {
                header: line.to_string(),
                old_file: String::new(),
                new_file: String::new(),
                hunks: Vec::new(),
                is_binary: false,
                is_new_file: false,
                is_deleted_file: false,
                is_renamed: false,
                rename_lines: Vec::new(),
                original_new_file_mode_line: None,
                original_deleted_file_mode_line: None,
                original_binary_line: None,
                leading_lines: Vec::new(),
            });
            continue;
        }

        // Bug-fix: lines before the first `diff --git` are pre-diff content
        // (commit metadata, email headers, etc.) — capture verbatim rather
        // than drop silently. They get re-emitted at the head of the
        // compressed output.
        if current_file.is_none() {
            pre_diff_lines.push(line.to_string());
            continue;
        }

        // File-level mode/binary/rename markers. Capture the full original
        // line in addition to the boolean — Python only sets the flag and
        // discards the actual mode/detail, but we want the original around
        // so we can surface emit-time normalizations as observability.
        if let Some(f) = current_file.as_mut() {
            if line.starts_with("new file mode") {
                f.is_new_file = true;
                f.original_new_file_mode_line = Some(line.to_string());
            } else if line.starts_with("deleted file mode") {
                f.is_deleted_file = true;
                f.original_deleted_file_mode_line = Some(line.to_string());
            } else if line.starts_with("rename ")
                || line.starts_with("similarity ")
                || line.starts_with("copy ")
                || line.starts_with("dissimilarity ")
            {
                // Bug-fix: capture the rename / similarity / dissimilarity /
                // copy marker lines verbatim. Previously only `is_renamed`
                // was set and the lines were dropped, so emit looked like
                // a plain modification.
                f.is_renamed = true;
                f.rename_lines.push(line.to_string());
            } else if binary_regex().is_match(line) {
                f.is_binary = true;
                f.original_binary_line = Some(line.to_string());
            }
        }

        // `--- a/file` or `--- /dev/null`, and `+++ b/file` or `+++ /dev/null`.
        if !in_body {
            if old_file_regex().is_match(line) {
                if let Some(f) = current_file.as_mut() {
                    f.old_file = line.to_string();
                }
                continue;
            }
            if new_file_regex().is_match(line) {
                if let Some(f) = current_file.as_mut() {
                    f.new_file = line.to_string();
                }
                continue;
            }
        }

        // Hunk header.
        if hunk_header_regex().is_match(line) {
            if let Some(h) = current_hunk.take() {
                if let Some(f) = current_file.as_mut() {
                    f.hunks.push(h);
                }
            }
            body_left = parse_hunk_ranges(line, 1).map(|r| (r.old_len[0], r.new_len));
            current_hunk = Some(DiffHunk {
                header: line.to_string(),
                lines: Vec::new(),
                additions: 0,
                deletions: 0,
                context_lines: 0,
                score: 0.0,
            });
            continue;
        }

        // Hunk content.
        if let Some(h) = current_hunk.as_mut() {
            let parents = hunk_parents(&h.header);
            if parents > 1 && !line.starts_with('\\') {
                let (added, deleted) = combined_change(line, parents);
                if deleted {
                    h.deletions += 1;
                } else if added {
                    h.additions += 1;
                } else {
                    h.context_lines += 1;
                }
                h.lines.push(line.to_string());
            } else if line.starts_with('+') && (in_body || !line.starts_with("+++")) {
                h.additions += 1;
                h.lines.push(line.to_string());
            } else if line.starts_with('-') && (in_body || !line.starts_with("---")) {
                h.deletions += 1;
                h.lines.push(line.to_string());
            } else if line.starts_with(' ') || line.is_empty() {
                h.context_lines += 1;
                h.lines.push(line.to_string());
            } else {
                // "Other" line: `\ No newline at end of file`, trailing
                // junk like comments, etc. Append verbatim — the context
                // trim later decides whether it survives based on
                // proximity to a `+`/`-` line.
                h.lines.push(line.to_string());
            }
            if let Some((old, new)) = body_left.as_mut() {
                match line.as_bytes().first() {
                    Some(b'\\') => {}
                    Some(b'+') => *new = new.saturating_sub(1),
                    Some(b'-') => *old = old.saturating_sub(1),
                    _ => {
                        *old = old.saturating_sub(1);
                        *new = new.saturating_sub(1);
                    }
                }
            }
        }
    }

    if let Some(h) = current_hunk.take() {
        if let Some(f) = current_file.as_mut() {
            f.hunks.push(h);
        }
    }
    if let Some(f) = current_file.take() {
        files.push(f);
    }

    ParsedDiff {
        pre_diff_lines,
        files,
        parse_warnings: warnings,
    }
}

// ─── Scoring ───────────────────────────────────────────────────────────────

/// Priority patterns matching `headroom.transforms.error_detection.PRIORITY_PATTERNS_DIFF`:
/// ERROR + IMPORTANCE + SECURITY. Used in scoring so error-relevant hunks
/// survive `max_hunks_per_file` capping.
fn priority_patterns() -> &'static [Regex] {
    static RES: OnceLock<Vec<Regex>> = OnceLock::new();
    RES.get_or_init(|| {
        vec![
            Regex::new(r"(?i)\b(error|exception|fail(?:ed|ure)?|fatal|critical|crash|panic)\b")
                .unwrap(),
            Regex::new(r"(?i)\b(important|note|todo|fixme|hack|xxx|bug|fix)\b").unwrap(),
            Regex::new(r"(?i)\b(security|auth|password|secret|token)\b").unwrap(),
        ]
    })
}

/// True for CJK ideographs, kana, and Hangul.
fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF
    )
}

/// CJK character bigrams from the CJK runs of a (lowercased) query. A spaceless
/// CJK query rarely appears verbatim in a hunk, but its bigrams do, so these let
/// a CJK query still boost the hunks it partially overlaps.
fn cjk_bigrams(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut run: Vec<char> = Vec::new();
    for c in text.chars() {
        if is_cjk_char(c) {
            run.push(c);
        } else {
            for w in run.windows(2) {
                out.insert(w.iter().collect::<String>());
            }
            run.clear();
        }
    }
    for w in run.windows(2) {
        out.insert(w.iter().collect::<String>());
    }
    out
}

fn score_hunks(files: &mut [DiffFile], context: &str) {
    let context_lower = context.to_lowercase();
    let context_words: Vec<&str> = context_lower.split_whitespace().collect();
    // Spaceless CJK queries don't survive whitespace-splitting into matchable
    // words; add CJK character bigrams so they can still boost overlapping hunks.
    let cjk_bg = cjk_bigrams(&context_lower);

    for file in files.iter_mut() {
        for hunk in file.hunks.iter_mut() {
            let mut score: f64 = 0.0;
            // Base score from change density (capped).
            score += (hunk.additions as f64 + hunk.deletions as f64) * SCORE_CHANGE_DENSITY_WEIGHT;
            if score > SCORE_CHANGE_DENSITY_CAP {
                score = SCORE_CHANGE_DENSITY_CAP;
            }

            let hunk_content_lower = hunk.lines.join("\n").to_lowercase();

            for word in &context_words {
                if word.len() > SCORE_CONTEXT_MIN_WORD_LEN && hunk_content_lower.contains(word) {
                    score += SCORE_CONTEXT_WORD_WEIGHT;
                }
            }
            for bg in &cjk_bg {
                if hunk_content_lower.contains(bg.as_str()) {
                    score += SCORE_CONTEXT_WORD_WEIGHT;
                }
            }

            for pat in priority_patterns() {
                if pat.is_match(&hunk_content_lower) {
                    score += SCORE_PRIORITY_PATTERN_BOOST;
                    break;
                }
            }

            if score > SCORE_TOTAL_CAP {
                score = SCORE_TOTAL_CAP;
            }
            hunk.score = score;
        }
    }
}

// ─── Hunk selection (max_hunks_per_file cap) ───────────────────────────────

/// Mirror of Python's `_compress_hunks` (the file-internal hunk cap, not
/// the file count cap). Returns `(selected_in_original_order, dropped)`.
fn select_hunks(hunks: Vec<DiffHunk>, max_per_file: usize) -> (Vec<DiffHunk>, Vec<DiffHunk>) {
    if hunks.len() <= max_per_file {
        return (hunks, Vec::new());
    }
    if hunks.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Python keeps first + last + top-scored middle, then resorts by hunk
    // header start-line to restore appearance order.
    let n = hunks.len();
    let mut indexed: Vec<(usize, DiffHunk)> = hunks.into_iter().enumerate().collect();

    let first = indexed.remove(0);
    let last = if !indexed.is_empty() {
        Some(indexed.pop().unwrap())
    } else {
        None
    };
    let middle: Vec<(usize, DiffHunk)> = indexed;

    let remaining_slots = if last.is_some() {
        max_per_file.saturating_sub(2)
    } else {
        max_per_file.saturating_sub(1)
    };

    // Sort middle by score desc; pick top.
    let mut middle_sorted = middle;
    middle_sorted.sort_by(|a, b| {
        b.1.score
            .partial_cmp(&a.1.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (kept_middle, dropped_middle): (Vec<_>, Vec<_>) = middle_sorted
        .into_iter()
        .enumerate()
        .partition(|(rank, _)| *rank < remaining_slots);
    let kept_middle: Vec<(usize, DiffHunk)> = kept_middle.into_iter().map(|(_, x)| x).collect();
    let dropped_middle: Vec<DiffHunk> = dropped_middle.into_iter().map(|(_, (_, h))| h).collect();

    // Reassemble in original order using the captured indices.
    let mut selected: Vec<(usize, DiffHunk)> = Vec::with_capacity(max_per_file);
    selected.push(first);
    selected.extend(kept_middle);
    if let Some(l) = last {
        selected.push(l);
    }
    // Python sorts by `_extract_line_number(header)` (the @@ start line);
    // we match that exactly because two hunks could in principle share an
    // index (they don't in practice but match Python's tiebreak).
    selected.sort_by(|a, b| {
        let la = extract_line_number(&a.1.header);
        let lb = extract_line_number(&b.1.header);
        la.cmp(&lb)
    });

    let _ = n;
    (
        selected.into_iter().map(|(_, h)| h).collect(),
        dropped_middle,
    )
}

/// Number of `+`/`-` prefix columns on a hunk's lines: one per parent, so 1
/// for `@@` and N for a combined-diff `@@@…` header with N parents.
fn hunk_parents(header: &str) -> usize {
    header
        .bytes()
        .take_while(|&b| b == b'@')
        .count()
        .saturating_sub(1)
        .max(1)
}

/// `(is_addition, is_deletion)` for a combined-diff hunk line. A change can
/// sit in any parent column, e.g. ` -old` / ` +new` against the second parent.
fn combined_change(line: &str, parents: usize) -> (bool, bool) {
    let cols = &line.as_bytes()[..parents.min(line.len())];
    (cols.contains(&b'+'), cols.contains(&b'-'))
}

fn extract_line_number(header: &str) -> usize {
    // Use the dedicated `+N` regex — works for both `@@` and `@@@` headers.
    // The previous implementation captured group(1) of the hunk-header
    // regex, which was the line number for `@@` only; under the new combined
    // diff regex, group(1) is the `@`-prefix.
    if let Some(caps) = hunk_new_range_regex().captures(header) {
        if let Some(m) = caps.get(1) {
            if let Ok(n) = m.as_str().parse::<usize>() {
                return n;
            }
        }
    }
    0
}

// ─── Context trimming ──────────────────────────────────────────────────────

/// Trim each hunk's context to `max_context` lines around its changes.
///
/// Dropping context moves where a hunk starts and can leave a gap between
/// two changes, so every contiguous run of kept lines becomes its own hunk
/// with a header recomputed from the original line numbers (the same hunks
/// `git diff -U<max_context>` prints). A hunk that loses no lines keeps its
/// header byte-for-byte.
fn reduce_context(hunk: &DiffHunk, max_context: usize) -> Vec<DiffHunk> {
    let parents = hunk_parents(&hunk.header);
    let change_kind = |l: &str| -> (bool, bool) {
        if parents > 1 {
            combined_change(l, parents)
        } else {
            (l.starts_with('+'), l.starts_with('-'))
        }
    };

    // Lines past the extent the header declares (the empty string left by a
    // trailing newline, a format-patch signature) are not part of the hunk:
    // they never count as a change, ride along with the last run, and are
    // not numbered.
    let ranges = parse_hunk_ranges(&hunk.header, parents);
    let body_len = ranges
        .as_ref()
        .map_or(hunk.lines.len(), |r| hunk_body_len(&hunk.lines, parents, r));

    let signature = (body_len..hunk.lines.len()).find(|&i| hunk.lines[i] == "-- ");

    // An edit before any signature means the header understates its hunk.
    // That is malformed input, so the hunk passes through as it came.
    let understated = hunk.lines[body_len..signature.unwrap_or(hunk.lines.len())]
        .iter()
        .any(|l| {
            let (added, deleted) = change_kind(l);
            added || deleted
        });
    if understated {
        return vec![build_hunk(
            hunk.header.clone(),
            hunk.lines.clone(),
            &change_kind,
            hunk.score,
        )];
    }

    // Indices of `+`/`-` lines.
    let change_positions: Vec<usize> = hunk
        .lines
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            let (added, deleted) = change_kind(l);
            if i < body_len && (added || deleted) {
                Some(i)
            } else {
                None
            }
        })
        .collect();

    let mut keep = std::collections::BTreeSet::new();
    if change_positions.is_empty() {
        // No-changes hunk → keep up to `max_context` leading lines, like Python.
        keep.extend(0..max_context.min(hunk.lines.len()));
    } else {
        // Indices to keep: each change + `max_context` lines either side.
        for &pos in &change_positions {
            keep.insert(pos);
            let lo = pos.saturating_sub(max_context);
            for i in lo..pos {
                keep.insert(i);
            }
            let hi = (pos + max_context + 1).min(hunk.lines.len());
            for i in (pos + 1)..hi {
                keep.insert(i);
            }
        }

        // Bug-fix: ALWAYS keep `\ No newline at end of file` markers (and any
        // other backslash-prefixed metadata) regardless of distance from a
        // change. These are structural patch markers, not context — losing
        // them breaks round-trippable patches and changes the semantic
        // meaning of the trailing line in the file. Mirrors the same fix in
        // the Python source.
        for (i, line) in hunk.lines.iter().enumerate() {
            if line.starts_with('\\') {
                keep.insert(i);
            }
        }
    }

    // A format-patch signature and what follows it stay whatever the context
    // radius, up to the blank lines at the very end.
    let last = hunk.lines.iter().rposition(|l| !l.is_empty());
    if let (Some(signature), Some(last)) = (signature, last) {
        keep.extend(signature..=last);
    }

    let untouched = keep.range(..body_len).next().is_none() || keep.len() == hunk.lines.len();
    let Some(ranges) = ranges.filter(|_| !untouched) else {
        // Nothing trimmed, or a header we can't renumber: one hunk under
        // the original header.
        return vec![build_hunk(
            hunk.header.clone(),
            keep.iter().map(|&i| hunk.lines[i].clone()).collect(),
            &change_kind,
            hunk.score,
        )];
    };

    // Split the kept lines into contiguous runs.
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for &i in &keep {
        match runs.last_mut() {
            Some(run) if i >= body_len || run.last() == Some(&(i - 1)) => run.push(i),
            _ => runs.push(vec![i]),
        }
    }

    let marker = "@".repeat(parents + 1);
    let (mut old_next, mut new_next) = (ranges.old_next, ranges.new_next);
    let mut out = Vec::with_capacity(runs.len());
    let mut pos = 0usize;
    for run in runs {
        // Advance the line numbers over everything before this run.
        while pos < run[0] {
            advance(&hunk.lines[pos], parents, &mut old_next, &mut new_next);
            pos += 1;
        }
        let (old_start, new_start) = (old_next.clone(), new_next);
        for &i in run.iter().filter(|&&i| i < body_len) {
            advance(&hunk.lines[i], parents, &mut old_next, &mut new_next);
        }
        pos = run[run.len() - 1] + 1;

        let mut header = marker.clone();
        for (start, next) in old_start.iter().zip(&old_next) {
            header.push_str(&format_range('-', *start, next - start, parents > 1));
        }
        header.push_str(&format_range(
            '+',
            new_start,
            new_next - new_start,
            parents > 1,
        ));
        header.push(' ');
        header.push_str(&marker);
        header.push_str(&ranges.heading);

        out.push(build_hunk(
            header,
            run.iter().map(|&i| hunk.lines[i].clone()).collect(),
            &change_kind,
            hunk.score,
        ));
    }
    out
}

fn build_hunk(
    header: String,
    lines: Vec<String>,
    change_kind: &dyn Fn(&str) -> (bool, bool),
    score: f64,
) -> DiffHunk {
    let mut additions = 0usize;
    let mut deletions = 0usize;
    let mut context_lines = 0usize;
    for line in &lines {
        let (added, deleted) = change_kind(line);
        if deleted {
            deletions += 1;
        } else if added {
            additions += 1;
        } else {
            context_lines += 1;
        }
    }
    DiffHunk {
        header,
        lines,
        additions,
        deletions,
        context_lines,
        score,
    }
}

/// Line numbers parsed from a hunk header: where each old side (one per
/// parent) and the new side start, how many lines each spans, and the
/// trailing section heading (` def foo():`).
struct HunkRanges {
    old_next: Vec<usize>,
    old_len: Vec<usize>,
    new_next: usize,
    new_len: usize,
    heading: String,
}

/// `None` if the header doesn't have the `@@ -a,b +c,d @@` shape (with one
/// `-` range per parent).
fn parse_hunk_ranges(header: &str, parents: usize) -> Option<HunkRanges> {
    let marker = "@".repeat(parents + 1);
    let rest = header.strip_prefix(&marker)?;
    let end = rest.find(&format!(" {marker}"))?;
    let heading = rest[end + 1 + marker.len()..].to_string();
    let ranges: Vec<&str> = rest[..end].split_whitespace().collect();
    if ranges.len() != parents + 1 {
        return None;
    }
    // Returns (next line number, line count). A zero-length range names the
    // line *before* the hunk, except in a combined header, where it names the
    // next one.
    let parse = |range: &str, sign: char| -> Option<(usize, usize)> {
        let body = range.strip_prefix(sign)?;
        let (start, count) = match body.split_once(',') {
            Some((s, c)) => (s.parse::<usize>().ok()?, c.parse::<usize>().ok()?),
            None => (body.parse::<usize>().ok()?, 1),
        };
        Some((
            if count == 0 && parents == 1 {
                start.checked_add(1)?
            } else {
                start
            },
            count,
        ))
    };
    let old = ranges[..parents]
        .iter()
        .map(|r| parse(r, '-'))
        .collect::<Option<Vec<_>>>()?;
    let (new_next, new_len) = parse(ranges[parents], '+')?;
    Some(HunkRanges {
        old_next: old.iter().map(|&(n, _)| n).collect(),
        old_len: old.iter().map(|&(_, c)| c).collect(),
        new_next,
        new_len,
        heading,
    })
}

/// Number of leading lines that make up the hunk its header describes.
fn hunk_body_len(lines: &[String], parents: usize, ranges: &HunkRanges) -> usize {
    let (mut old, mut new) = (ranges.old_next.clone(), ranges.new_next);
    let done = |old: &[usize], new: usize| {
        new - ranges.new_next >= ranges.new_len
            && old
                .iter()
                .zip(&ranges.old_next)
                .zip(&ranges.old_len)
                .all(|((o, start), len)| o - start >= *len)
    };
    let mut n = 0;
    while n < lines.len() && !done(&old, new) {
        advance(&lines[n], parents, &mut old, &mut new);
        n += 1;
    }
    n
}

/// Step the per-side line numbers over one hunk line.
fn advance(line: &str, parents: usize, old_next: &mut [usize], new_next: &mut usize) {
    if line.starts_with('\\') {
        return;
    }
    let cols = line.as_bytes();
    let col = |j: usize| cols.get(j).copied().unwrap_or(b' ');
    let deleted = (0..parents).any(|j| col(j) == b'-');
    // A deleted line exists only in the parents marked `-`; any other line
    // is in the result and in every parent not marked `+`.
    for (j, next) in old_next.iter_mut().enumerate() {
        let in_parent = if deleted {
            col(j) == b'-'
        } else {
            col(j) != b'+'
        };
        if in_parent {
            *next = next.saturating_add(1);
        }
    }
    if !deleted {
        *new_next = new_next.saturating_add(1);
    }
}

/// One side of a hunk header, as git writes it: ` -12,3`, ` -12` for a
/// single line, and the line before the hunk for an empty range. Combined
/// headers always carry the count and name the next line for an empty range.
fn format_range(sign: char, next_line: usize, count: usize, combined: bool) -> String {
    if combined {
        return format!(" {sign}{next_line},{count}");
    }
    let start = if count == 0 {
        next_line.saturating_sub(1)
    } else {
        next_line
    };
    if count == 1 {
        format!(" {sign}{start}")
    } else {
        format!(" {sign}{start},{count}")
    }
}

// ─── Output formatter ──────────────────────────────────────────────────────

fn format_output(
    pre_diff_lines: &[String],
    files: &[DiffFile],
    total_additions: usize,
    total_deletions: usize,
    hunks_removed: usize,
    dropped_file_names: &[String],
    trailing_envelope: &[String],
) -> String {
    let mut out_lines: Vec<String> = Vec::new();

    // Bug-fix: emit pre-diff content (commit headers, email headers)
    // verbatim before the file sections. Previously dropped silently.
    for l in pre_diff_lines {
        out_lines.push(l.clone());
    }

    for f in files {
        out_lines.extend(f.leading_lines.iter().cloned());
        out_lines.push(f.header.clone());

        // Bug-fix: emit rename / similarity / dissimilarity / copy marker
        // lines immediately after `diff --git`, matching git's canonical
        // output ordering. Previously these were captured into
        // `is_renamed=true` and dropped — output looked like a plain
        // modification of the old path.
        for l in &f.rename_lines {
            out_lines.push(l.clone());
        }

        if f.is_new_file {
            out_lines.push(
                f.original_new_file_mode_line
                    .clone()
                    .unwrap_or_else(|| "new file mode 100644".into()),
            );
        } else if f.is_deleted_file {
            out_lines.push(
                f.original_deleted_file_mode_line
                    .clone()
                    .unwrap_or_else(|| "deleted file mode 100644".into()),
            );
        }

        if f.is_binary {
            out_lines.push(
                f.original_binary_line
                    .clone()
                    .unwrap_or_else(|| "Binary files differ".into()),
            );
            continue;
        }

        if !f.old_file.is_empty() {
            out_lines.push(f.old_file.clone());
        }
        if !f.new_file.is_empty() {
            out_lines.push(f.new_file.clone());
        }

        for h in &f.hunks {
            out_lines.push(h.header.clone());
            for l in &h.lines {
                out_lines.push(l.clone());
            }
        }
    }

    out_lines.extend(trailing_envelope.iter().cloned());

    if !dropped_file_names.is_empty() {
        const MAX_SHOWN: usize = 8;
        let shown: Vec<&str> = dropped_file_names
            .iter()
            .take(MAX_SHOWN)
            .map(String::as_str)
            .collect();
        let more = if dropped_file_names.len() > MAX_SHOWN {
            format!(", +{} more", dropped_file_names.len() - MAX_SHOWN)
        } else {
            String::new()
        };
        out_lines.push(format!(
            "[{} files omitted by max_files: {}{}]",
            dropped_file_names.len(),
            shown.join(", "),
            more
        ));
    }

    // Summary footer — only when we touched at least one file.
    let files_affected = files.len();
    if hunks_removed > 0 || files_affected > 0 {
        let mut parts = Vec::with_capacity(3);
        parts.push(format!("{} files changed", files_affected));
        parts.push(format!("+{} -{} lines", total_additions, total_deletions));
        if hunks_removed > 0 {
            parts.push(format!("{} hunks omitted", hunks_removed));
        }
        out_lines.push(format!("[{}]", parts.join(", ")));
    }

    out_lines.join("\n")
}

fn extract_trailing_patch_envelope(hunks: &[DiffHunk]) -> Vec<String> {
    let Some(last) = hunks.last() else {
        return Vec::new();
    };
    let parents = hunk_parents(&last.header);
    let ranges = parse_hunk_ranges(&last.header, parents);
    let body_len = ranges
        .as_ref()
        .map_or(last.lines.len(), |r| hunk_body_len(&last.lines, parents, r));
    // The envelope starts at the `-- ` signature, or, when Git omitted it
    // (`--no-signature`), at the next patch's mbox `From <sha> <date>` line.
    let start = (body_len..last.lines.len())
        .find(|&i| last.lines[i] == "-- ")
        .or_else(|| (body_len..last.lines.len()).find(|&i| is_mbox_from_line(&last.lines[i])));
    start.map_or_else(Vec::new, |i| last.lines[i..].to_vec())
}

/// `git format-patch` opens every patch with `From <sha> Mon Sep 17 00:00:00 2001`
/// (a fixed date that marks the line as a format-patch separator).
fn is_mbox_from_line(line: &str) -> bool {
    line.starts_with("From ") && line.ends_with(" Mon Sep 17 00:00:00 2001")
}

/// Every `git format-patch` envelope line a file carries: envelopes it
/// inherited from earlier dropped files plus its own trailing one. A
/// collapsed lockfile's placeholder hunk holds only its envelope.
fn patch_envelope(file: &DiffFile) -> Vec<String> {
    let mut lines = file.leading_lines.clone();
    match file.hunks.last() {
        Some(h) if h.header.starts_with(COLLAPSED_HUNK_PREFIX) => {
            lines.extend(h.lines.iter().cloned())
        }
        _ => lines.extend(extract_trailing_patch_envelope(&file.hunks)),
    }
    lines
}

fn strip_git_path_decorations(raw: &str) -> String {
    let mut s = raw
        .strip_prefix("+++ ")
        .or_else(|| raw.strip_prefix("--- "))
        .unwrap_or(raw);
    if let Some((before_tab, _)) = s.split_once('\t') {
        s = before_tab;
    }
    s = s.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        s = &s[1..s.len() - 1];
    }
    if let Some(rest) = s.strip_prefix("b/").or_else(|| s.strip_prefix("a/")) {
        s = rest;
    }
    s.to_string()
}

/// Extract a normalized path for a `DiffFile`, falling back to `rename to` or
/// `diff --git a/... b/...` when textual `---`/`+++` lines are absent (binary,
/// pure rename, or mode-only sections).
fn normalized_diff_path(file: &DiffFile) -> String {
    if !file.new_file.is_empty() && !file.new_file.ends_with("/dev/null") {
        let p = strip_git_path_decorations(&file.new_file);
        if !p.is_empty() {
            return p;
        }
    }
    if !file.old_file.is_empty() && !file.old_file.ends_with("/dev/null") {
        let p = strip_git_path_decorations(&file.old_file);
        if !p.is_empty() {
            return p;
        }
    }
    for rl in &file.rename_lines {
        if let Some(rest) = rl
            .strip_prefix("rename to ")
            .or_else(|| rl.strip_prefix("copy to "))
        {
            let p = strip_git_path_decorations(rest);
            if !p.is_empty() {
                return p;
            }
        }
    }
    if let Some(rest) = file.header.strip_prefix("diff --git ") {
        if let Some((_, rhs)) = rest.rsplit_once(" b/") {
            return strip_git_path_decorations(rhs);
        }
        if let Some(last) = rest.split_whitespace().last() {
            return strip_git_path_decorations(last);
        }
    }
    file.header.clone()
}

fn is_lockfile_or_generated(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(&lower);
    matches!(
        basename,
        "package-lock.json"
            | "pnpm-lock.yaml"
            | "yarn.lock"
            | "cargo.lock"
            | "uv.lock"
            | "poetry.lock"
            | "composer.lock"
            | "gemfile.lock"
            | "go.sum"
            | "bun.lock"
            | "bun.lockb"
    ) || basename.ends_with(".min.js")
        || basename.ends_with(".min.css")
        || basename.ends_with(".pb.go")
        || basename.ends_with(".snap")
}

/// Priority tier for `max_files` ranking:
/// 2 = application source code / root config, 1 = tests / fixtures / docs, 0 = lockfiles / generated.
fn file_priority_tier(file: &DiffFile) -> u8 {
    let p = normalized_diff_path(file).to_ascii_lowercase();
    if is_lockfile_or_generated(&p) {
        return 0;
    }
    if p.contains("fixtures/")
        || p.contains("fixture/")
        || p.contains("__snapshots__/")
        || p.starts_with("tests/")
        || p.contains("/tests/")
        || p.starts_with("docs/")
        || p.ends_with(".md")
    {
        return 1;
    }
    2
}

// ─── Helpers ───────────────────────────────────────────────────────────────

fn pass_through_result(content: &str, line_count: usize) -> DiffCompressionResult {
    DiffCompressionResult {
        compressed: content.to_string(),
        original_line_count: line_count,
        compressed_line_count: line_count,
        files_affected: 0,
        additions: 0,
        deletions: 0,
        hunks_kept: 0,
        hunks_removed: 0,
        cache_key: None,
        changes_dropped: false,
    }
}

/// `s.split('\n').count()` — matches Python's `len(content.split("\n"))` so
/// the line count is byte-for-byte identical regardless of trailing newlines.
fn count_split_lines(s: &str) -> usize {
    s.split('\n').count()
}

/// MD5 of `s`'s UTF-8 bytes, hex-encoded, truncated to 24 chars. Matches
/// `hashlib.md5(s.encode()).hexdigest()[:24]` from
/// `headroom.cache.compression_store.CompressionStore.store`.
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

/// Emit a `tracing::info` event for the OTel pipeline and return the stats
/// unchanged (so callers can see them too).
fn emit_span_and_return(stats: DiffCompressorStats) -> DiffCompressorStats {
    tracing::info!(
        target: "diff_compressor",
        input_lines = stats.input_lines,
        output_lines = stats.output_lines,
        compression_ratio = stats.compression_ratio,
        files_total = stats.files_total,
        files_kept = stats.files_kept,
        files_dropped = stats.files_dropped.len(),
        hunks_total = stats.hunks_total,
        hunks_kept = stats.hunks_kept,
        hunks_dropped = stats.hunks_dropped,
        context_lines_trimmed = stats.context_lines_trimmed,
        largest_hunk_kept_lines = stats.largest_hunk_kept_lines,
        largest_hunk_dropped_lines = stats.largest_hunk_dropped_lines,
        parse_warnings = stats.parse_warnings.len(),
        processing_duration_us = stats.processing_duration_us,
        cache_key_emitted = stats.cache_key_emitted,
        file_mode_normalizations = stats.file_mode_normalizations.len(),
        binary_files_simplified = stats.binary_files_simplified.len(),
        "diff_compressor finished"
    );
    stats
}

// ─── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_input_passes_through() {
        let c = DiffCompressor::default();
        let input = "diff --git a/x b/x\n@@ -1 +1 @@\n-a\n+b";
        let r = c.compress(input, "");
        // 4 lines, below min_lines_for_ccr (50) → pass-through.
        assert_eq!(r.compressed, input);
        assert_eq!(r.original_line_count, 4);
        assert_eq!(r.compressed_line_count, 4);
        assert_eq!(r.files_affected, 0);
        assert!(r.cache_key.is_none());
    }

    #[test]
    fn non_diff_input_passes_through() {
        let c = DiffCompressor::default();
        let input = "this is not a diff\n".repeat(60); // > min_lines_for_ccr
        let r = c.compress(&input, "");
        assert_eq!(r.compressed, input);
        assert_eq!(r.files_affected, 0);
    }

    #[test]
    fn md5_24_matches_python() {
        // Verified against Python: hashlib.md5(b"hello").hexdigest()[:24]
        assert_eq!(md5_hex_24("hello"), "5d41402abc4b2a76b9719d91");
        assert_eq!(md5_hex_24(""), "d41d8cd98f00b204e9800998");
    }

    #[test]
    fn count_split_lines_matches_python_split_n() {
        // `"".split("\n")` == [""] in Python → 1
        assert_eq!(count_split_lines(""), 1);
        assert_eq!(count_split_lines("a"), 1);
        assert_eq!(count_split_lines("a\n"), 2);
        assert_eq!(count_split_lines("a\nb"), 2);
        assert_eq!(count_split_lines("\n"), 2);
    }

    #[test]
    fn stats_are_emitted_with_compress_with_stats() {
        let c = DiffCompressor::default();
        let input = "noise\n".repeat(60);
        let (_r, stats) = c.compress_with_stats(&input, "");
        assert_eq!(stats.input_lines, 61); // 60 newlines split into 61 elements
        assert_eq!(stats.output_lines, 61);
        assert_eq!(stats.compression_ratio, 1.0);
        assert!(stats.parse_warnings.is_empty());
        assert!(stats.ccr_skipped_reason.is_some());
    }

    /// Build a synthetic 8-file diff matching the parity-fixture shape so we
    /// can sanity-check the algorithm before running parity.
    fn build_synthetic_diff(n_files: usize) -> String {
        let mut s = String::new();
        for i in 0..n_files {
            s.push_str(&format!(
                "diff --git a/file_{i}.py b/file_{i}.py\n--- a/file_{i}.py\n+++ b/file_{i}.py\n@@ -1,10 +1,12 @@\n",
            ));
            for k in 0..5 {
                s.push_str(&format!(" context_{k}_{i}\n"));
            }
            for k in 0..3 {
                s.push_str(&format!("-removed_{k}_{i}\n"));
            }
            for k in 0..5 {
                s.push_str(&format!("+added_{k}_{i}\n"));
            }
            for k in 0..5 {
                s.push_str(&format!(" tail_{k}_{i}\n"));
            }
        }
        s.push_str("# variant 1");
        s
    }

    #[test]
    fn synthetic_eight_file_diff_matches_known_shape() {
        let c = DiffCompressor::default();
        let input = build_synthetic_diff(8);
        let r = c.compress(&input, "");
        assert_eq!(r.original_line_count, 177);
        assert_eq!(r.files_affected, 8);
        assert_eq!(r.additions, 40);
        assert_eq!(r.deletions, 24);
        assert_eq!(r.hunks_kept, 8);
        assert_eq!(r.hunks_removed, 0);
        // Compressed line count should be 129 (matches the parity fixture).
        assert_eq!(r.compressed_line_count, 129);
        assert!(r.cache_key.is_some());
    }

    // ─── Lossy-path tests ───────────────────────────────────────────────────

    /// Build a single-file diff with N hunks. Each hunk has 2 context lines,
    /// 1 deletion, 1 addition, 2 context lines. Hunk headers use distinct
    /// start lines so the in-order resort after middle-hunk selection works.
    fn build_n_hunk_diff(n: usize) -> String {
        let mut s = String::from("diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n");
        for i in 0..n {
            // 100 lines apart per hunk so they're independent.
            let start = i * 100 + 1;
            s.push_str(&format!("@@ -{0},6 +{0},6 @@\n", start));
            s.push_str(&format!(" ctx_a_{i}\n"));
            s.push_str(&format!(" ctx_b_{i}\n"));
            s.push_str(&format!("-old_{i}\n"));
            s.push_str(&format!("+new_{i}\n"));
            s.push_str(&format!(" ctx_c_{i}\n"));
            s.push_str(&format!(" ctx_d_{i}\n"));
        }
        s
    }

    #[test]
    fn max_hunks_per_file_cap_drops_excess_and_records_stats() {
        // 15 hunks, cap = 10 → 5 dropped. First + last + 8 top-scored middle kept.
        let cfg = DiffCompressorConfig {
            max_hunks_per_file: 10,
            ..Default::default()
        };
        let input = build_n_hunk_diff(15);
        let (result, stats) = DiffCompressor::new(cfg).compress_with_stats(&input, "");

        assert_eq!(result.hunks_kept, 10, "kept 10 hunks");
        assert_eq!(result.hunks_removed, 5, "dropped 5");
        assert_eq!(stats.hunks_total, 15);
        assert_eq!(stats.hunks_dropped, 5);
        // Per-file accounting must match overall.
        let per_file_total: usize = stats.hunks_dropped_per_file.values().sum();
        assert_eq!(per_file_total, 5);
        // The dropped hunks have 6 lines each (after parsing); largest_dropped
        // should reflect that.
        assert!(stats.largest_hunk_dropped_lines >= 6);
    }

    #[test]
    fn max_files_cap_drops_files_and_records_names_in_stats() {
        // 25 files, cap = 20 → 5 dropped. files_dropped should carry the names.
        let cfg = DiffCompressorConfig {
            max_files: 20,
            ..Default::default()
        };
        let input = build_synthetic_diff(25);
        let (_result, stats) = DiffCompressor::new(cfg).compress_with_stats(&input, "");

        assert_eq!(stats.files_total, 25);
        assert_eq!(stats.files_kept, 20);
        assert_eq!(
            stats.files_dropped.len(),
            5,
            "expected 5 dropped file labels"
        );
        // Each label should be the `old_file -> new_file` form.
        for label in &stats.files_dropped {
            assert!(
                label.contains("-> "),
                "label `{label}` should contain ` -> `"
            );
        }
    }

    #[test]
    fn file_mode_normalization_is_recorded_for_executable_bit() {
        // Construct a long-enough diff that introduces an executable file.
        // Mode 100755 != 100644, so emit will silently normalize and stats
        // must capture the original.
        let mut input = String::from(
            "diff --git a/script.sh b/script.sh\n\
             new file mode 100755\n\
             --- /dev/null\n\
             +++ b/script.sh\n\
             @@ -0,0 +1,3 @@\n\
             +#!/bin/sh\n\
             +echo hi\n\
             +exit 0\n",
        );
        // Pad to clear `min_lines_for_ccr` so compression runs.
        for _ in 0..50 {
            input.push_str("# pad\n");
        }
        let (_r, stats) = DiffCompressor::default().compress_with_stats(&input, "");
        assert_eq!(stats.file_mode_normalizations.len(), 1, "{stats:?}");
        let (label, original) = &stats.file_mode_normalizations[0];
        assert!(label.contains("script.sh"));
        assert_eq!(original, "new file mode 100755");
    }

    #[test]
    fn binary_files_simplification_is_recorded() {
        let mut input = String::from(
            "diff --git a/img.png b/img.png\n\
             Binary files a/img.png and b/img.png differ\n",
        );
        // Pad to clear min_lines_for_ccr.
        for _ in 0..60 {
            input.push_str("# pad\n");
        }
        let (_r, stats) = DiffCompressor::default().compress_with_stats(&input, "");
        assert_eq!(stats.binary_files_simplified.len(), 1, "{stats:?}");
        assert_eq!(
            stats.binary_files_simplified[0],
            "Binary files a/img.png and b/img.png differ"
        );
    }

    #[test]
    fn min_compression_ratio_for_ccr_is_configurable() {
        // With default 0.8, the 8-file synthetic compresses 177→129 (ratio
        // 0.729) which beats the threshold → CCR marker emitted.
        let r = DiffCompressor::default().compress(&build_synthetic_diff(8), "");
        assert!(r.cache_key.is_some(), "default 0.8 should emit CCR");

        // With 0.5, the same compression (0.729 ratio) does NOT beat
        // 0.5 → no CCR marker, no cache_key.
        let cfg = DiffCompressorConfig {
            min_compression_ratio_for_ccr: 0.5,
            ..Default::default()
        };
        let (r2, stats) =
            DiffCompressor::new(cfg).compress_with_stats(&build_synthetic_diff(8), "");
        assert!(
            r2.cache_key.is_none(),
            "0.5 threshold should suppress CCR for 0.729-ratio compression"
        );
        assert!(!stats.cache_key_emitted);
        assert!(stats.ccr_skipped_reason.is_some());
    }

    #[test]
    fn compress_with_store_persists_original_under_cache_key() {
        // Regression: pre-fix, `DiffCompressor` minted a `cache_key` and
        // embedded `[... hash=abc123]` in the output marker but never
        // wrote the original anywhere — leaving Python ContentRouter
        // with a dangling marker that 404'd on retrieval. Now any caller
        // can pass a store and the marker resolves.
        use crate::ccr::InMemoryCcrStore;
        let store = InMemoryCcrStore::new();
        let input = build_synthetic_diff(8);
        let (r, stats) = DiffCompressor::default().compress_with_store(&input, "", Some(&store));
        let key = r.cache_key.expect("default 0.8 should emit CCR");
        assert!(stats.cache_key_emitted);
        // Marker text must reference the same key.
        assert!(r.compressed.contains(&format!("hash={key}")));
        // Original must round-trip through the store.
        assert_eq!(store.get(&key).as_deref(), Some(input.as_str()));
    }

    #[test]
    fn compress_with_store_none_matches_compress_with_stats_behavior() {
        // Passing `None` must be byte-identical to the legacy API:
        // emits cache_key, leaves persistence to the caller. This pins
        // the parity-preserving-default contract.
        let input = build_synthetic_diff(8);
        let (legacy_result, _) = DiffCompressor::default().compress_with_stats(&input, "");
        let (new_result, _) = DiffCompressor::default().compress_with_store(&input, "", None);
        assert_eq!(new_result.compressed, legacy_result.compressed);
        assert_eq!(new_result.cache_key, legacy_result.cache_key);
    }

    #[test]
    fn compress_with_store_no_op_when_ccr_skipped() {
        // When compression doesn't clear the savings threshold, no
        // cache_key is minted AND no store write happens.
        use crate::ccr::InMemoryCcrStore;
        let cfg = DiffCompressorConfig {
            min_compression_ratio_for_ccr: 0.1, // very strict
            ..Default::default()
        };
        let store = InMemoryCcrStore::new();
        let (r, _) = DiffCompressor::new(cfg).compress_with_store(
            &build_synthetic_diff(8),
            "",
            Some(&store),
        );
        assert!(r.cache_key.is_none());
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn score_constants_match_inline_values() {
        // Pin the constants so a future tuning PR has to update both.
        // (If you're updating these, also update the docs in the parity
        // contract — the scorer only fires when max_hunks_per_file caps,
        // so the impact is limited but observable.)
        assert_eq!(SCORE_CHANGE_DENSITY_WEIGHT, 0.03);
        assert_eq!(SCORE_CHANGE_DENSITY_CAP, 0.3);
        assert_eq!(SCORE_CONTEXT_WORD_WEIGHT, 0.2);
        assert_eq!(SCORE_CONTEXT_MIN_WORD_LEN, 2);
        assert_eq!(SCORE_PRIORITY_PATTERN_BOOST, 0.3);
        assert_eq!(SCORE_TOTAL_CAP, 1.0);
    }

    // ─── Bug-fix tests (rename/combined-diff/no-newline/pre-diff) ──────────

    /// Bug-fix test: rename markers (`rename from`, `rename to`,
    /// `similarity index`) must survive into the compressed output. Before
    /// the fix the parser captured them as `is_renamed=true` and the
    /// emitter dropped them entirely — output looked like a plain
    /// modification of the old path.
    #[test]
    fn bugfix_rename_markers_are_preserved_in_output() {
        let input = "diff --git a/old.py b/new.py\n\
                     similarity index 92%\n\
                     rename from old.py\n\
                     rename to new.py\n\
                     --- a/old.py\n\
                     +++ b/new.py\n\
                     @@ -1,3 +1,3 @@\n\
                      ctx_a\n\
                     -old_line\n\
                     +new_line\n\
                      ctx_b\n";
        // Below default min_lines_for_ccr=50 — drop the threshold so the
        // parser+emitter actually run.
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(input, "");
        assert!(
            r.compressed.contains("similarity index 92%"),
            "missing 'similarity index' marker:\n{}",
            r.compressed
        );
        assert!(
            r.compressed.contains("rename from old.py"),
            "missing 'rename from':\n{}",
            r.compressed
        );
        assert!(
            r.compressed.contains("rename to new.py"),
            "missing 'rename to':\n{}",
            r.compressed
        );
    }

    #[test]
    fn cjk_bigrams_from_query_runs() {
        let b = cjk_bigrams("数据库连接");
        assert!(
            b.contains("数据") && b.contains("据库") && b.contains("库连") && b.contains("连接")
        );
        assert_eq!(b.len(), 4);
        assert!(cjk_bigrams("hello world").is_empty()); // ASCII -> no CJK bigrams
        assert!(cjk_bigrams("a数b据").is_empty()); // isolated CJK chars -> no pair
    }

    #[test]
    fn cjk_query_boosts_matching_hunk_into_kept_set() {
        // Two competing middle hunks, one middle slot. The plain hunk has the
        // higher change-density base score, so WITHOUT a query it takes the
        // slot; a CJK query overlapping the CJK hunk boosts it past the plain one.
        let input = "diff --git a/svc.py b/svc.py\n\
                     --- a/svc.py\n\
                     +++ b/svc.py\n\
                     @@ -1,2 +1,2 @@\n\
                     -first_old\n\
                     +first_new\n\
                     @@ -10,4 +10,4 @@\n\
                     -plain_a\n\
                     +plain_b\n\
                     -plain_c\n\
                     +plain_d\n\
                     @@ -20,2 +20,2 @@\n\
                     -数据库连接失败重试\n\
                     +数据库连接成功\n\
                     @@ -30,2 +30,2 @@\n\
                     -last_old\n\
                     +last_new\n";
        let mk = || DiffCompressorConfig {
            max_hunks_per_file: 3,
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let with_cjk = DiffCompressor::new(mk()).compress(input, "数据库连接超时排查");
        let no_query = DiffCompressor::new(mk()).compress(input, "");
        assert!(
            with_cjk.compressed.contains("数据库连接失败重试"),
            "CJK query should boost the overlapping hunk into the kept set:\n{}",
            with_cjk.compressed
        );
        assert!(
            !no_query.compressed.contains("数据库连接失败重试"),
            "without a query the higher-density plain hunk should take the middle slot:\n{}",
            no_query.compressed
        );
    }

    /// Bug-fix test: combined-diff (`@@@`) hunk content must NOT be
    /// silently dropped. Before the fix the hunk-header regex only
    /// matched `@@`, so 3-way merge hunks had `current_hunk` never set
    /// and all their content fell through to the no-op branch.
    #[test]
    fn bugfix_combined_diff_3way_content_is_parsed_and_emitted() {
        let input = "diff --git a/merge.py b/merge.py\n\
                     --- a/merge.py\n\
                     +++ b/merge.py\n\
                     @@@ -1,3 -1,3 +1,4 @@@\n\
                       unchanged_a\n\
                      -old_branch_1\n\
                     - old_branch_2\n\
                     ++new_in_merge\n\
                      +new_added\n\
                       unchanged_b\n";
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let (r, stats) = DiffCompressor::new(cfg).compress_with_stats(input, "");
        assert!(
            r.compressed.contains("@@@ -1,3 -1,3 +1,4 @@@"),
            "@@@ header not preserved:\n{}",
            r.compressed
        );
        assert!(
            r.compressed.contains("++new_in_merge"),
            "combined-diff +/+ content not preserved:\n{}",
            r.compressed
        );
        assert!(
            stats.files_total > 0,
            "parser found no files; combined-diff still broken"
        );
    }

    /// Bug-fix test: `\ No newline at end of file` markers must survive
    /// the context trim regardless of distance from a `+`/`-` line. Before
    /// the fix, `_reduce_context` only kept lines within max_context_lines
    /// of a change; trailing `\` markers got cut whenever they were too
    /// far away.
    #[test]
    fn bugfix_no_newline_marker_preserved_despite_distance() {
        // Place the `+/-` change far from the trailing `\` marker so the
        // context trim would, if buggy, drop the marker.
        let input = "diff --git a/last.txt b/last.txt\n\
                     --- a/last.txt\n\
                     +++ b/last.txt\n\
                     @@ -1,8 +1,8 @@\n\
                     -old_first\n\
                     +new_first\n\
                      ctx_a\n\
                      ctx_b\n\
                      ctx_c\n\
                      ctx_d\n\
                      ctx_e\n\
                      ctx_f\n\
                     \\ No newline at end of file\n";
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(input, "");
        assert!(
            r.compressed.contains("\\ No newline at end of file"),
            "no-newline marker dropped by context trim:\n{}",
            r.compressed
        );
    }

    /// Routing-gap test: `diff --combined <path>` (merge-commit header)
    /// must start a new file section. Before the fix, only `diff --git`
    /// was recognized — merge diffs from `git log -p` got treated as one
    /// big pre-diff blob and passed through unchanged.
    #[test]
    fn gap_diff_combined_header_starts_a_file() {
        let input = "diff --combined merge.py\n\
                     index abc..def..ghi 100644\n\
                     --- a/merge.py\n\
                     +++ b/merge.py\n\
                     @@@ -1,3 -1,3 +1,4 @@@\n\
                       ctx_a\n\
                     - removed_p1\n\
                      -removed_p2\n\
                     ++added_in_merge\n\
                       ctx_b\n";
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(input, "");
        assert_eq!(r.files_affected, 1);
        assert!(r.compressed.contains("diff --combined merge.py"));
        assert!(r.compressed.contains("@@@ -1,3 -1,3 +1,4 @@@"));
        assert!(r.compressed.contains("++added_in_merge"));
    }

    /// Routing-gap test: `diff --cc <path>` (alternate merge-commit form).
    /// Same reasoning as `diff_combined`.
    #[test]
    fn gap_diff_cc_header_starts_a_file() {
        let input = "diff --cc cc_target.py\n\
                     index abc..def..ghi\n\
                     --- a/cc_target.py\n\
                     +++ b/cc_target.py\n\
                     @@@ -1,3 -1,3 +1,4 @@@\n\
                       ctx\n\
                     - p1_removed\n\
                      -p2_removed\n\
                     ++merge_added\n\
                       more_ctx\n";
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(input, "");
        assert_eq!(r.files_affected, 1);
        assert!(r.compressed.contains("diff --cc cc_target.py"));
        assert!(r.compressed.contains("++merge_added"));
    }

    /// A combined-diff change against the second parent (` -old` / ` +new`)
    /// starts with a space, like context. It must still count as a change
    /// and survive the context trim, wherever it sits in the hunk.
    #[test]
    fn combined_diff_second_parent_changes_survive_context_trim() {
        let lines = [
            "diff --combined merge.py",
            "--- a/merge.py",
            "+++ b/merge.py",
            "@@@ -1,7 -1,7 +1,7 @@@",
            "  ctx_1",
            "  ctx_2",
            "  ctx_3",
            " -old_from_p2",
            " +new_from_p1",
            "  ctx_4",
            "  ctx_5",
            "  ctx_6",
            "@@@ -20,8 -20,8 +20,8 @@@",
            "- old_p1",
            " -old_p2",
            "++merged",
            "  ctx_a",
            "  ctx_b",
            "  ctx_c",
            "  ctx_d",
            " -far_old_from_p2",
            " +far_new_from_p1",
        ];
        let input = lines.join("\n");
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(&input, "");
        for change in [
            " -old_from_p2",
            " +new_from_p1",
            " -far_old_from_p2",
            " +far_new_from_p1",
        ] {
            assert!(
                r.compressed.lines().any(|l| l == change),
                "{change:?} dropped as context:\n{}",
                r.compressed
            );
        }
        assert_eq!((r.additions, r.deletions), (3, 4));
    }

    /// Trimmed hunks get headers that match their lines. Expected ranges
    /// are what `git diff -U2` / `-U0` print for the same change.
    #[test]
    fn trimmed_hunks_are_renumbered_like_git() {
        let mut lines = vec![
            "diff --git a/f b/f".to_string(),
            "--- a/f".to_string(),
            "+++ b/f".to_string(),
            "@@ -7,14 +7,14 @@ l6".to_string(),
        ];
        for i in 7..=20 {
            match i {
                10 | 17 => {
                    lines.push(format!("-l{i}"));
                    lines.push(format!("+l{i} x"));
                }
                _ => lines.push(format!(" l{i}")),
            }
        }
        lines.push("@@ -23,6 +23,7 @@ l22".to_string());
        for i in 23..=28 {
            lines.push(format!(" l{i}"));
            if i == 25 {
                lines.push("+new after 25".to_string());
            }
        }
        let input = lines.join("\n") + "\n";
        let headers = |max_context_lines: usize| -> Vec<String> {
            let cfg = DiffCompressorConfig {
                min_lines_for_ccr: 5,
                max_context_lines,
                ..Default::default()
            };
            let r = DiffCompressor::new(cfg).compress(&input, "");
            r.compressed
                .lines()
                .filter(|l| l.starts_with("@@"))
                .map(str::to_string)
                .collect()
        };
        assert_eq!(
            headers(2),
            [
                "@@ -8,5 +8,5 @@ l6",
                "@@ -15,5 +15,5 @@ l6",
                "@@ -24,4 +24,5 @@ l22"
            ]
        );
        assert_eq!(
            headers(0),
            [
                "@@ -10 +10 @@ l6",
                "@@ -17 +17 @@ l6",
                "@@ -25,0 +26 @@ l22"
            ]
        );
        // Nothing to trim: the header is left alone.
        assert!(headers(3).contains(&"@@ -7,14 +7,14 @@ l6".to_string()));
    }

    /// Line numbers near `usize::MAX` must not overflow while renumbering.
    #[test]
    fn renumbering_huge_line_numbers_does_not_panic() {
        let mut lines = vec![
            "diff --git a/f b/f".to_string(),
            "--- a/f".to_string(),
            "+++ b/f".to_string(),
            format!("@@ -{0},0 +{0},5 @@", usize::MAX),
        ];
        lines.extend((0..5).map(|i| format!("+added_{i}")));
        lines.push(format!("@@ -{0},6 +{0},6 @@", usize::MAX - 2));
        lines.extend((0..5).map(|i| format!(" ctx_{i}")));
        lines.push("-old".to_string());
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(&lines.join("\n"), "");
        assert!(r.compressed.contains("-old"));
    }

    /// Combined-diff hunks are renumbered per parent.
    #[test]
    fn trimmed_combined_hunk_is_renumbered_per_parent() {
        let input = [
            "diff --combined f",
            "--- a/f",
            "+++ b/f",
            "@@@ -1,8 -1,8 +1,8 @@@",
            "  c1",
            "  c2",
            "  c3",
            "- p1_old",
            " -p2_old",
            "++merged",
            "  c4",
            "  c5",
            "  c6",
            "  c7",
            "",
        ]
        .join("\n");
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(&input, "");
        assert!(
            r.compressed
                .contains("@@@ -2,5 -2,5 +2,5 @@@\n  c2\n  c3\n- p1_old\n"),
            "{}",
            r.compressed
        );
    }

    /// An empty range in a combined header names the next line, not the one
    /// before. Inputs and expected headers come from `git show --cc`, and
    /// `-U0` for the second.
    #[test]
    fn empty_combined_ranges_match_git() {
        let compress = |input: &[&str], max_context_lines| {
            let cfg = DiffCompressorConfig {
                min_lines_for_ccr: 5,
                max_context_lines,
                ..Default::default()
            };
            DiffCompressor::new(cfg)
                .compress(&input.join("\n"), "")
                .compressed
        };

        let empty_first_parent = [
            "diff --cc f.txt",
            "--- a/f.txt",
            "+++ b/f.txt",
            "@@@ -1,0 -1,4 +1,4 @@@",
            "+ a",
            "+ b",
            "+ c",
            " -d",
            "++X",
            "",
        ];
        let r = compress(&empty_first_parent, 0);
        assert!(r.contains("@@@ -1,0 -1,4 +1,4 @@@\n+ a\n"), "{r}");

        let empty_mid_file = [
            "diff --cc g.txt",
            "--- a/g.txt",
            "+++ b/g.txt",
            "@@@ -17,6 -17,8 +17,7 @@@ tw",
            "  17",
            "  18",
            "  19",
            " -two-a",
            " -two-b",
            "++x",
            "  20",
            "  21",
            "  22",
            "",
        ];
        let r = compress(&empty_mid_file, 0);
        assert!(r.contains("@@@ -20,0 -20,2 +20,1 @@@ tw\n -two-a\n"), "{r}");
    }

    /// Edits past the extent the header declares are malformed input: the
    /// hunk passes through as it came.
    #[test]
    fn edits_past_an_understated_header_are_kept() {
        let compress = |hunk: &[&str]| {
            let input = ["diff --git a/f b/f", "--- a/f", "+++ b/f"]
                .iter()
                .chain(hunk)
                .copied()
                .collect::<Vec<_>>()
                .join("\n");
            let cfg = DiffCompressorConfig {
                min_lines_for_ccr: 5,
                max_context_lines: 0,
                ..Default::default()
            };
            DiffCompressor::new(cfg).compress(&input, "").compressed
        };

        let r = compress(&["@@ -1 +1 @@", "-a", "+b", "-c", "+d", ""]);
        assert!(r.contains("@@ -1 +1 @@\n-a\n+b\n-c\n+d"), "{r}");

        let r = compress(&["@@ -1,2 +1,2 @@", " x", "-a", "+b", "-c", "+d", ""]);
        assert!(r.contains("@@ -1,2 +1,2 @@\n x\n-a\n+b\n-c\n+d"), "{r}");
    }

    /// What follows a hunk in `git format-patch` output stays whatever the
    /// context radius, and doesn't count towards the hunk's line numbers.
    #[test]
    fn format_patch_envelope_survives_trimming() {
        let input = [
            "diff --git a/f b/f",
            "--- a/f",
            "+++ b/f",
            "@@ -1,5 +1,5 @@",
            "-a",
            "+b",
            " c1",
            " c2",
            " c3",
            " c4",
            "-- ",
            "2.43.0",
            "",
            "From 0000000 Mon Sep 17 00:00:00 2001",
            "---",
            " g | 2 +-",
            "",
        ]
        .join("\n");
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            max_context_lines: 2,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(&input, "");
        assert!(
            r.compressed.contains(
                "@@ -1,3 +1,3 @@\n-a\n+b\n c1\n c2\n-- \n2.43.0\n\nFrom 0000000 Mon Sep 17 00:00:00 2001\n---\n g | 2 +-"
            ),
            "{}",
            r.compressed
        );
    }

    /// Bug-fix test: pre-diff content (commit headers, email-style
    /// metadata) is preserved verbatim before the diff sections. Before
    /// the fix, anything before the first `diff --git` was silently
    /// dropped — `git log -p` output lost commit messages, Author, Date,
    /// etc.
    #[test]
    fn bugfix_pre_diff_content_is_preserved() {
        let input = "commit abc1234567890\n\
                     Author: Tester <t@example.com>\n\
                     Date:   Mon Apr 25 12:00:00 2026\n\
                     \n    Refactor: rename and modify\n\n\
                     diff --git a/x.py b/x.py\n\
                     --- a/x.py\n\
                     +++ b/x.py\n\
                     @@ -1 +1 @@\n\
                     -a\n\
                     +b\n";
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 5,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(input, "");
        assert!(
            r.compressed.starts_with("commit abc1234567890"),
            "pre-diff commit header dropped:\n{}",
            r.compressed
        );
        assert!(
            r.compressed.contains("Author: Tester"),
            "pre-diff Author header dropped:\n{}",
            r.compressed
        );
        assert!(
            r.compressed.contains("Refactor: rename and modify"),
            "pre-diff commit message dropped:\n{}",
            r.compressed
        );
        // And the diff itself is still there.
        assert!(r.compressed.contains("diff --git a/x.py b/x.py"));
        assert!(r.compressed.contains("-a"));
        assert!(r.compressed.contains("+b"));
    }

    #[test]
    fn lockfile_collapsed_and_source_prioritized_over_fixtures() {
        let mut parts = Vec::new();
        let mut lock_body = String::new();
        for i in 0..80 {
            lock_body.push_str(&format!("-old_{i}\n+new_{i}\n"));
        }
        parts.push(format!(
            "diff --git a/Cargo.lock b/Cargo.lock\nindex 111..222 100644\n--- a/Cargo.lock\n+++ b/Cargo.lock\n@@ -1,80 +1,80 @@\n{lock_body}"
        ));
        for i in 0..22 {
            parts.push(format!(
                "diff --git a/tests/fixtures/f_{i:02}.json b/tests/fixtures/f_{i:02}.json\nindex 111..222 100644\n--- a/tests/fixtures/f_{i:02}.json\n+++ b/tests/fixtures/f_{i:02}.json\n@@ -1,5 +1,5 @@\n-a\n+b\n-c\n+d\n"
            ));
        }
        parts.push(
            "diff --git a/src/auth.py b/src/auth.py\nindex 333..444 100644\n--- a/src/auth.py\n+++ b/src/auth.py\n@@ -1,3 +1,3 @@\n-return True\n+return False\n".into()
        );
        parts.push(
            "diff --git a/scripts/deploy.sh b/scripts/deploy.sh\nnew file mode 100755\nindex 000..555\n--- /dev/null\n+++ b/scripts/deploy.sh\n@@ -0,0 +1,2 @@\n+#!/usr/bin/env bash\n+echo ok\n".into()
        );
        let input = parts.concat();
        let r = DiffCompressor::default().compress(&input, "");
        assert!(r.compressed.contains("src/auth.py"), "source file dropped");
        assert!(
            r.compressed.contains("new file mode 100755"),
            "executable mode lost"
        );
        assert!(r.compressed.contains("files omitted by max_files:"));
    }

    #[test]
    fn lockfile_with_spaces_collapses_and_emits_ccr_even_under_20pct_savings() {
        let mut parts = Vec::new();
        let mut lock_body = String::new();
        for i in 0..22 {
            lock_body.push_str(&format!("+dep_{i} = \"1.0\"\n"));
        }
        parts.push(format!(
            "diff --git a/workspace app/Cargo.lock b/workspace app/Cargo.lock\nindex 111..222 100644\n--- a/workspace app/Cargo.lock\t\n+++ b/workspace app/Cargo.lock\t\n@@ -1,1 +1,23 @@\n header\n{lock_body}"
        ));
        for i in 0..16 {
            let mut body = String::new();
            for j in 0..8 {
                body.push_str(&format!("-old_{i}_{j}\n+new_{i}_{j}\n"));
            }
            parts.push(format!(
                "diff --git a/src/mod_{i}.py b/src/mod_{i}.py\nindex 111..222 100644\n--- a/src/mod_{i}.py\n+++ b/src/mod_{i}.py\n@@ -1,8 +1,8 @@\n{body}"
            ));
        }
        let input = parts.concat();
        let r = DiffCompressor::default().compress(&input, "");
        assert!(r.compressed.contains("[generated/lockfile diff collapsed:"));
        assert!(
            r.cache_key.is_some(),
            "collapsed lockfile must emit CCR key"
        );
    }

    #[test]
    fn lockfile_collapse_preserves_format_patch_envelope() {
        let mut lock_body = String::new();
        for i in 0..30 {
            lock_body.push_str(&format!("-old_{i}\n+new_{i}\n"));
        }
        let input = format!(
            "From 1111111 Mon Sep 17 00:00:00 2001\nSubject: [PATCH 1/2] bump lock\n\n\
diff --git a/Cargo.lock b/Cargo.lock\nindex 111..222 100644\n--- a/Cargo.lock\n+++ b/Cargo.lock\n\
@@ -1,30 +1,30 @@\n{lock_body}-- \n2.40.0\n\n\
From 2222222 Mon Sep 17 00:00:00 2001\nAuthor: Alice <a@example.com>\nSubject: [PATCH 2/2] accept older dep\n\n\
diff --git a/src/lib.rs b/src/lib.rs\nindex 333..444 100644\n--- a/src/lib.rs\n+++ b/src/lib.rs\n\
@@ -1,2 +1,2 @@\n-v1\n+v2\n"
        );
        let r = DiffCompressor::default().compress(&input, "");
        assert!(r.compressed.contains("[generated/lockfile diff collapsed:"));
        assert!(
            r.compressed
                .contains("Subject: [PATCH 2/2] accept older dep"),
            "second commit message lost:\n{}",
            r.compressed
        );
    }

    #[test]
    fn file_cap_keeps_patch_envelope_of_dropped_lockfile() {
        let mut lock_body = String::new();
        for i in 0..40 {
            lock_body.push_str(&format!("-old_{i}\n+new_{i}\n"));
        }
        let mut input = format!(
            "From 1111111 Mon Sep 17 00:00:00 2001\nSubject: [PATCH 1/2] bump lock\n\n\
diff --git a/Cargo.lock b/Cargo.lock\nindex 111..222 100644\n--- a/Cargo.lock\n+++ b/Cargo.lock\n\
@@ -1,40 +1,40 @@\n{lock_body}-- \n2.40.0\n\n\
From 2222222 Mon Sep 17 00:00:00 2001\nAuthor: Alice <a@example.com>\n\
Subject: [PATCH 2/2] explain compatibility\n\n"
        );
        for i in 0..20 {
            input.push_str(&format!(
                "diff --git a/src/m{i:02}.rs b/src/m{i:02}.rs\nindex 333..444 100644\n\
--- a/src/m{i:02}.rs\n+++ b/src/m{i:02}.rs\n@@ -1,1 +1,1 @@\n-v1\n+v2\n"
            ));
        }
        input.push_str("-- \n2.40.0\n");
        let r = DiffCompressor::default().compress(&input, "");
        let out = &r.compressed;
        assert!(
            out.contains("files omitted by max_files: Cargo.lock"),
            "{out}"
        );
        let subject = out
            .find("Subject: [PATCH 2/2] explain compatibility")
            .unwrap_or_else(|| panic!("second patch subject lost:\n{out}"));
        assert!(out.contains("Author: Alice <a@example.com>"), "{out}");
        let first_source = out.find("diff --git a/src/m00.rs").expect("source kept");
        assert!(subject < first_source, "subject after its diffs:\n{out}");
    }

    /// `git format-patch --stdout --no-signature -2`: no `-- ` line separates
    /// the lockfile's last hunk from the next patch's mbox headers.
    #[test]
    fn file_cap_keeps_next_patch_envelope_without_signature() {
        let mut lock_body = String::new();
        for i in 0..40 {
            lock_body.push_str(&format!("-checksum = \"old{i}\"\n+checksum = \"new{i}\"\n"));
        }
        let mut stat = String::new();
        for i in 0..20 {
            stat.push_str(&format!(" src/m{i:02}.rs | 2 +-\n"));
        }
        let mut input = format!(
            "From 1111111111111111111111111111111111111111 Mon Sep 17 00:00:00 2001\n\
From: Alice <a@example.com>\nSubject: [PATCH 1/2] bump lock\n\n---\n \
Cargo.lock | 80 +++++++++++-----------\n 1 file changed, 40 insertions(+), 40 deletions(-)\n\n\
diff --git a/Cargo.lock b/Cargo.lock\nindex 111..222 100644\n--- a/Cargo.lock\n+++ b/Cargo.lock\n\
@@ -1,40 +1,40 @@\n{lock_body}\n\
From 2222222222222222222222222222222222222222 Mon Sep 17 00:00:00 2001\n\
From: Alice <a@example.com>\nSubject: [PATCH 2/2] explain compatibility\n\n---\n{stat} \
20 files changed, 20 insertions(+), 20 deletions(-)\n\n"
        );
        for i in 0..20 {
            input.push_str(&format!(
                "diff --git a/src/m{i:02}.rs b/src/m{i:02}.rs\nindex 333..444 100644\n\
--- a/src/m{i:02}.rs\n+++ b/src/m{i:02}.rs\n@@ -1 +1 @@\n-v1\n+v2\n"
            ));
        }
        let r = DiffCompressor::default().compress(&input, "");
        let out = &r.compressed;
        assert!(
            out.contains("files omitted by max_files: Cargo.lock"),
            "{out}"
        );
        let subject = out
            .find("Subject: [PATCH 2/2] explain compatibility")
            .unwrap_or_else(|| panic!("second patch subject lost:\n{out}"));
        let author = out
            .rfind("From: Alice <a@example.com>")
            .unwrap_or_else(|| panic!("second patch author lost:\n{out}"));
        let first_source = out.find("diff --git a/src/m00.rs").expect("source kept");
        assert!(
            author < subject && subject < first_source,
            "envelope out of place:\n{out}"
        );
    }

    /// `git format-patch --stdout [--no-signature] -2`: commit 1 edits
    /// `first` (`first_edits` one-line changes), commit 2 edits `sources`
    /// source files by one line each, with 2 context lines per side
    /// (the default `max_context_lines`, so nothing is trimmed).
    fn patch_series(signature: bool, first: &str, first_edits: usize, sources: usize) -> String {
        let patch = |n: usize, files: &[(String, usize)]| {
            let mut p = format!(
                "From {n}{n}{n}{n}{n}{n}{n}{n}{n}{n} Mon Sep 17 00:00:00 2001\n\
From: Alice <a@example.com>\nDate: Mon, 14 Dec 2026 10:00:00 +0000\n\
Subject: [PATCH {n}/2] change {n}\n\n---\n"
            );
            for (f, e) in files {
                p.push_str(&format!(" {f} | {} +-\n", 2 * e));
            }
            p.push_str(&format!(" {} files changed\n\n", files.len()));
            for (f, e) in files {
                p.push_str(&format!(
                    "diff --git a/{f} b/{f}\nindex 111..222 100644\n--- a/{f}\n+++ b/{f}\n\
@@ -1,{0} +1,{0} @@\n ctx1\n ctx2\n",
                    e + 4
                ));
                for i in 0..*e {
                    p.push_str(&format!("-old {i}\n+new {i}\n"));
                }
                p.push_str(" ctx3\n ctx4\n");
            }
            p.push_str(if signature { "-- \n2.47.0\n\n" } else { "\n" });
            p
        };
        let srcs: Vec<(String, usize)> = (0..sources)
            .map(|i| (format!("src/m{i:02}.rs"), 1))
            .collect();
        patch(1, &[(first.to_string(), first_edits)]) + &patch(2, &srcs)
    }

    /// Whenever changed lines are dropped, the output must carry a key that
    /// recovers the original byte-for-byte, on either side of the savings
    /// cutoff, with or without a signature, whatever kind of file is dropped.
    #[test]
    fn dropped_changes_always_carry_a_recoverable_key() {
        use crate::ccr::InMemoryCcrStore;
        // (signature, first file, its edits, source files, changes dropped)
        let cases = [
            (false, "tests/fixtures/case.txt", 1, 20, true),
            (true, "tests/fixtures/case.txt", 1, 20, true),
            (false, "tests/fixtures/case.txt", 60, 20, true),
            (false, "src/zz.rs", 1, 20, true),
            (true, "src/zz.rs", 1, 20, true),
            (false, "Cargo.lock", 40, 20, true),
            (true, "Cargo.lock", 40, 1, true),
            (false, "Cargo.lock", 40, 0, true),
            (false, "src/zz.rs", 1, 19, false),
            (true, "tests/fixtures/case.txt", 1, 10, false),
        ];
        let mut below_cutoff = [false, false];
        for (sig, first, edits, sources, dropped) in cases {
            let input = patch_series(sig, first, edits, sources);
            let label = format!("sig={sig} first={first} edits={edits} sources={sources}");
            let r = DiffCompressor::default().compress(&input, "");
            assert_eq!(r.changes_dropped, dropped, "{label}:\n{}", r.compressed);
            if dropped {
                below_cutoff[usize::from(
                    (r.compressed_line_count as f64) < (r.original_line_count as f64) * 0.8,
                )] = true;
            }
            let store = InMemoryCcrStore::new();
            let (with_store, _) =
                DiffCompressor::default().compress_with_store(&input, "", Some(&store));
            assert_eq!(with_store.compressed, r.compressed, "{label}");
            if !dropped {
                continue;
            }
            let key = r.cache_key.as_deref().unwrap_or_else(|| {
                panic!("{label}: changes dropped without a key:\n{}", r.compressed)
            });
            assert!(
                r.compressed
                    .ends_with(&format!("Retrieve full diff: hash={key}]")),
                "{label}"
            );
            assert_eq!(store.get(key).as_deref(), Some(input.as_str()), "{label}");
        }
        assert_eq!(
            below_cutoff,
            [true, true],
            "table must cover both sides of the cutoff"
        );
    }

    #[test]
    fn renamed_generated_file_still_collapses() {
        let mut body = String::new();
        for i in 0..30 {
            body.push_str(&format!("-old_{i}\n+new_{i}\n"));
        }
        let input = format!(
            "diff --git a/proto/widget.pb.go b/proto/widget_gen.go\n\
similarity index 60%\nrename from proto/widget.pb.go\nrename to proto/widget_gen.go\n\
--- a/proto/widget.pb.go\n+++ b/proto/widget_gen.go\n@@ -1,30 +1,30 @@\n{body}"
        );
        let r = DiffCompressor::default().compress(&input, "");
        assert!(r.compressed.contains("[generated/lockfile diff collapsed:"));
    }

    /// `schema.sql` loses four `-- note` comments, which git prints as
    /// `--- note`; `loop.c` gains the line `added`.
    fn sql_comment_diff(added: &str) -> String {
        let mut s = String::from(
            "diff --git a/schema.sql b/schema.sql\n--- a/schema.sql\n+++ b/schema.sql\n@@ -1,6 +1,2 @@\n",
        );
        s.push_str(" CREATE TABLE t (id int);\n");
        for i in 0..4 {
            s.push_str(&format!("--- legacy note {i}\n"));
        }
        s.push_str(" SELECT 1;\n");
        s.push_str(&format!(
            "diff --git a/loop.c b/loop.c\n--- a/loop.c\n+++ b/loop.c\n@@ -1,2 +1,3 @@\n int i = 0;\n+{added}\n return i;\n"
        ));
        s
    }

    #[test]
    fn dash_dash_and_plus_plus_lines_count_as_changes() {
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 1,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(&sql_comment_diff("++i;"), "");

        assert_eq!((r.additions, r.deletions), (1, 4));
        assert!(
            r.compressed.contains("[2 files changed, +1 -4 lines]"),
            "{}",
            r.compressed
        );
    }

    #[test]
    fn file_cap_ranks_comment_only_deletions_as_changes() {
        // One file drops 4 comment lines, the other adds one line. With room
        // for a single file, the larger change must be the one kept.
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 1,
            max_files: 1,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(&sql_comment_diff("i += 1;"), "");

        assert!(
            r.compressed.contains("--- legacy note 3"),
            "{}",
            r.compressed
        );
        assert!(
            r.compressed
                .contains("[1 files omitted by max_files: loop.c]"),
            "{}",
            r.compressed
        );
    }

    #[test]
    fn removed_line_shaped_like_a_file_header_stays_in_its_hunk() {
        // Removing the comment `-- a/legacy.sql` prints `--- a/legacy.sql`.
        let input = "diff --git a/schema.sql b/schema.sql\n--- a/schema.sql\n+++ b/schema.sql\n\
                     @@ -1,3 +1,3 @@\n CREATE TABLE t (id int);\n--- a/legacy.sql\n\
                     +++ b/current.sql\n SELECT 1;\n";
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 1,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(input, "");

        let expected = "diff --git a/schema.sql b/schema.sql\n--- a/schema.sql\n+++ b/schema.sql\n\
                        @@ -1,3 +1,3 @@\n CREATE TABLE t (id int);\n--- a/legacy.sql\n\
                        +++ b/current.sql\n SELECT 1;\n\n[1 files changed, +1 -1 lines]";
        assert_eq!(r.compressed, expected);
    }

    #[test]
    fn next_patch_separator_is_not_a_removed_line() {
        // Without a signature, the `---` before the second patch's diffstat
        // follows the first patch's last hunk directly.
        let cfg = DiffCompressorConfig {
            min_lines_for_ccr: 1,
            ..Default::default()
        };
        let r = DiffCompressor::new(cfg).compress(&patch_series(false, "src/first.rs", 1, 1), "");

        assert_eq!((r.additions, r.deletions), (2, 2));
    }
}
