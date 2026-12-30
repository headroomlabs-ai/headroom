//! Adaptive compression sizing via information saturation detection.
//!
//! Direct port of `headroom/transforms/adaptive_sizer.py`. Used by
//! `smart_crusher`'s array crushers to decide *how many* items to keep —
//! statistically, by detecting the "knee point" of an information
//! saturation curve.
//!
//! # Algorithm overview
//!
//! Three-tier decision:
//! 1. **Fast path**: trivial cases (`n <= 8` → keep all) and near-total
//!    redundancy (≤3 unique-by-simhash → keep that count).
//! 2. **Standard**: Kneedle on cumulative unique-bigram coverage curve.
//!    Coverage stops growing → that's the knee → return that count.
//! 3. **Validation**: zlib-ratio sanity check. If keeping `k` items
//!    produces a much-more-redundant subset than the full set, bump
//!    `k` by 20%.
//!
//! # Parity-relevant subtleties
//!
//! - `_simhash` hashes character 4-grams via MD5, then aggregates bits
//!   via weighted voting. Take the first 64 bits of the MD5 digest as a
//!   big-endian `u64` — Python does `int(hex[:16], 16)` which is exactly
//!   that. Per-character iteration matches Python's `str` slicing
//!   (codepoints, not bytes).
//! - `compute_unique_bigram_curve` operates on whitespace-split words.
//!   Single-word items emit `(word, "")`. Empty-string items emit
//!   `("", "")`. Both languages must agree byte-for-byte on the set
//!   cardinality.
//! - `find_knee` requires `> 0.05` deviation from the diagonal in
//!   normalized space; threshold is strict (`<` returns None).
//! - `_validate_with_zlib` uses `zlib.compress(..., level=1)`. We use
//!   `flate2` with the default miniz_oxide backend; for typical inputs
//!   the output length matches CPython's libz at level=1 closely enough
//!   that the 15% ratio-diff threshold absorbs any per-byte drift.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use md5::{Digest, Md5};
use std::collections::{HashMap, HashSet};
use std::io::Write;

/// Maximum number of items fingerprinted for similarity clustering. Larger
/// untrusted item lists are sampled evenly so clustering work is bounded.
const MAX_CLUSTER_ITEMS: usize = 2_000;

/// Maximum bytes of one item fed to [`simhash`]. A single multi-megabyte line
/// would otherwise hash millions of 4-character grams.
const MAX_SIMHASH_ITEM_BYTES: usize = 8 * 1024;

/// Maximum total item bytes hashed across the sampled items.
const MAX_CLUSTER_BYTES: usize = 512 * 1024;

/// Compute the optimal number of items to keep via information saturation.
///
/// Direct port of `compute_optimal_k` (Python `adaptive_sizer.py:27-106`).
/// Similarity clustering and the coverage curve run on an evenly spaced sample
/// of at most `MAX_CLUSTER_ITEMS` items (with bounded bytes fed to [`simhash`]),
/// so large untrusted lists cannot force quadratic work; inputs within the
/// item-count and byte caps behave exactly as before. A redundant sample decides
/// for the whole list only once every item is known to repeat a sampled one.
///
/// # Arguments
///
/// - `items`: string representations of items in importance order.
/// - `bias`: multiplier on the knee point (>1 = keep more, <1 = compress
///   harder).
/// - `min_k`: lower bound on the return value.
/// - `max_k`: upper bound; `None` means "no cap" (i.e. up to `items.len()`).
pub fn compute_optimal_k(items: &[&str], bias: f64, min_k: usize, max_k: Option<usize>) -> usize {
    let n = items.len();
    let effective_max = max_k.unwrap_or(n);

    // Tier 1: fast path.
    if n <= 8 {
        return n.min(effective_max);
    }

    let sampled = items.len() > MAX_CLUSTER_ITEMS;
    let sample = sample_items(items);
    let bounded = bounded_items(&sample);
    let fingerprints: Vec<u64> = bounded.items.iter().map(|s| simhash(s)).collect();

    // Values the sample missed are unknown, so its counts only hold for the
    // whole list when there are none.
    let covers_all = !sampled || sample_covers_all_values(items, &sample);

    // Near-total redundancy: stop counting once a 4th cluster appears.
    let capped_unique = count_clusters(&fingerprints, 3, Some(3));
    if capped_unique <= 3 {
        let trusted_unique = if !covers_all {
            None
        } else if bounded.truncated {
            // Prefix agreement alone can hide distinct bodies past the cap;
            // verify full equality within the bounded clusters.
            verified_cluster_count(&sample, &fingerprints, 3)
        } else {
            Some(capped_unique)
        };
        return match trusted_unique {
            Some(unique) => min_k.max(unique).min(effective_max),
            // Uncertain (unverified truncation or unsampled values): keep up to
            // the caller's cap instead of collapsing to minimum retention.
            None => min_k.max(n).min(effective_max),
        };
    }

    // Exact cluster count over the bounded sample drives the diversity ratio.
    let unique_count = count_clusters(&fingerprints, 3, None);

    // Tier 2: Kneedle on bigram-coverage curve, using the same byte-capped
    // item view so large items cannot blow up bigram allocation.
    // A covered list fits the byte budget whole: measure it directly, because
    // scaling a sample's knee overshoots when a few values repeat in a pattern.
    let measured_in_full = sampled && covers_all;
    let curve_items = if measured_in_full {
        items
    } else {
        &bounded.items
    };
    let curve = compute_unique_bigram_curve(curve_items);
    let mut knee = find_knee(&curve).map(|k| scale_sample_knee(k, n, curve_items.len()));

    // Diversity ratio: fraction of the measured items that are genuinely unique.
    debug_assert!(!fingerprints.is_empty());
    let diversity_ratio = unique_count as f64 / curve_items.len() as f64;

    knee = match knee {
        None => {
            // No saturation found — scale keep-fraction with diversity.
            // diversity ~1.0 → keep 100%; ~0.0 → keep 30%.
            let keep_fraction = 0.3 + 0.7 * diversity_ratio;
            Some(min_k.max((n as f64 * keep_fraction) as usize))
        }
        Some(k) if diversity_ratio > 0.7 => {
            // Knee found, but high diversity — apply diversity floor so
            // we don't drop below `n * (0.3 + 0.7 * diversity)`.
            let floor = min_k.max((n as f64 * (0.3 + 0.7 * diversity_ratio)) as usize);
            Some(k.max(floor))
        }
        some => some,
    };

    let knee = knee.unwrap_or(min_k); // defensive — knee path always sets Some above

    // Apply bias multiplier. Python: `int(knee * bias)`.
    let mut k = min_k.max((knee as f64 * bias) as usize);
    k = k.min(effective_max);

    // Tier 3: zlib-ratio validation. Skip once the joined full item text
    // (including the `\n` separators) exceeds the byte budget: joining and
    // compressing untrusted multi-megabyte items is its own amplification
    // path, and the ratio heuristic is not needed at that size.
    if should_validate_with_zlib(items) {
        k = validate_with_zlib(items, k, effective_max, 0.15);
    }

    // Final clamp.
    min_k.max(k.min(effective_max))
}

/// Find the knee in a monotonically-increasing curve (Kneedle).
///
/// Direct port of `find_knee` (Python `adaptive_sizer.py:109-154`).
/// Returns the 1-indexed count `knee_idx + 1` so the caller can use it
/// directly as a "keep this many" value.
pub fn find_knee(curve: &[usize]) -> Option<usize> {
    let n = curve.len();
    if n < 3 {
        return None;
    }

    let x_min: usize = 0;
    let x_max: usize = n - 1;
    let y_min = curve[0] as f64;
    let y_max = curve[n - 1] as f64;

    if (y_max - y_min).abs() < f64::EPSILON {
        // Flat curve — all items are identical.
        // Python returns the literal `1`.
        return Some(1);
    }

    let x_range = (x_max - x_min) as f64;
    let y_range = y_max - y_min;

    let mut max_diff: f64 = -1.0;
    let mut knee_idx: Option<usize> = None;

    for (i, &y) in curve.iter().enumerate() {
        let x_norm = (i - x_min) as f64 / x_range;
        let y_norm = (y as f64 - y_min) / y_range;
        let diff = y_norm - x_norm;
        if diff > max_diff {
            max_diff = diff;
            knee_idx = Some(i);
        }
    }

    if max_diff < 0.05 {
        return None;
    }

    knee_idx.map(|i| i + 1)
}

/// True for CJK ideographs, kana, and Hangul. Code-point ranges kept
/// byte-identical with the Python `_is_cjk_char` for adaptive-sizer parity.
fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF
    )
}

/// Cumulative unique-bigram coverage curve.
///
/// Direct port of `compute_unique_bigram_curve` (Python
/// `adaptive_sizer.py:157-182`). Each item contributes its word-level
/// bigrams; single-word items contribute `(word, "")`. A spaceless CJK item
/// (no whitespace to split on) uses character bigrams instead, so CJK lists
/// produce a real coverage curve rather than one pseudo-bigram per item. The
/// curve at index `k` is the running count of unique bigrams after seeing
/// `items[0..=k]`.
pub fn compute_unique_bigram_curve(items: &[&str]) -> Vec<usize> {
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut curve: Vec<usize> = Vec::with_capacity(items.len());

    for item in items {
        let lower = item.to_lowercase();
        let words: Vec<&str> = lower.split_whitespace().collect();
        if words.len() >= 2 {
            for j in 0..words.len() - 1 {
                seen.insert((words[j].to_string(), words[j + 1].to_string()));
            }
        } else if let Some(w) = words.first() {
            let chars: Vec<char> = w.chars().collect();
            if chars.len() >= 2 && chars.iter().any(|&c| is_cjk_char(c)) {
                // Spaceless CJK item: synthesize character bigrams.
                for j in 0..chars.len() - 1 {
                    seen.insert((chars[j].to_string(), chars[j + 1].to_string()));
                }
            } else {
                seen.insert((w.to_string(), String::new()));
            }
        } else {
            // Empty item.
            seen.insert((String::new(), String::new()));
        }
        curve.push(seen.len());
    }

    curve
}

/// 64-bit SimHash fingerprint of a text string.
///
/// Direct port of `_simhash` (Python `adaptive_sizer.py:185-214`).
/// Algorithm:
/// 1. Iterate character 4-grams (sliding window). For input shorter
///    than 4 chars, the loop runs once with the entire string as the
///    only "gram". Empty input still iterates once with `""`.
/// 2. Hash each gram with MD5; take the first 64 bits as a big-endian
///    `u64`. (Python: `int(hexdigest()[:16], 16)`.)
/// 3. For each bit position 0..64, increment a vote counter when the
///    bit is set, decrement when clear.
/// 4. Final fingerprint: bit `j` is set iff `votes[j] > 0` (strict).
pub fn simhash(text: &str) -> u64 {
    let mut votes: [i32; 64] = [0; 64];

    if text.is_ascii() {
        // ASCII lowercasing is byte-wise and never changes the length, so
        // hash the 4-byte windows directly without per-gram allocations.
        let bytes = text.as_bytes();
        let n = bytes.len();
        // Python: `range(max(1, len(text_lower) - 3))`. For n<=3, this is
        // `range(1)` (single iteration on the whole string). For n>=4 it's
        // `range(n-3)`.
        let iter_count = if n <= 3 { 1 } else { n - 3 };
        for i in 0..iter_count {
            let end = (i + 4).min(n);
            let mut gram = [0u8; 4];
            for (k, b) in bytes[i..end].iter().enumerate() {
                gram[k] = b.to_ascii_lowercase();
            }
            fold_votes(&mut votes, md5_u64(&gram[..end - i]));
        }
        return fingerprint_from_votes(&votes);
    }

    let lower = text.to_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    let n = chars.len();
    let iter_count = if n <= 3 { 1 } else { n - 3 };

    for i in 0..iter_count {
        // 4-character window starting at char index i, streamed into MD5
        // without allocating a String per gram.
        let mut hasher = Md5::new();
        let mut buf = [0u8; 4];
        for &c in &chars[i..(i + 4).min(n)] {
            hasher.update(c.encode_utf8(&mut buf).as_bytes());
        }
        let digest = hasher.finalize();
        let h = u64::from_be_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        fold_votes(&mut votes, h);
    }

    fingerprint_from_votes(&votes)
}

/// First 8 bytes of MD5 as a big-endian `u64`, mirroring Python's
/// `int(hexdigest()[:16], 16)`.
fn md5_u64(bytes: &[u8]) -> u64 {
    let digest = Md5::digest(bytes);
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[inline]
fn fold_votes(votes: &mut [i32; 64], h: u64) {
    for (j, vote) in votes.iter_mut().enumerate() {
        if (h >> j) & 1 == 1 {
            *vote += 1;
        } else {
            *vote -= 1;
        }
    }
}

fn fingerprint_from_votes(votes: &[i32; 64]) -> u64 {
    let mut fingerprint: u64 = 0;
    for (j, &v) in votes.iter().enumerate() {
        if v > 0 {
            fingerprint |= 1 << j;
        }
    }
    fingerprint
}

/// Hamming distance between two 64-bit SimHash fingerprints.
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Evenly spaced sample of at most `MAX_CLUSTER_ITEMS` item references.
fn sample_items<'a>(items: &[&'a str]) -> Vec<&'a str> {
    let n = items.len();
    let sample_len = n.min(MAX_CLUSTER_ITEMS);
    if n <= sample_len {
        return items.to_vec();
    }
    (0..sample_len)
        .map(|k| items[k * (n - 1) / (sample_len - 1)])
        .collect()
}

/// True when every item exactly equals a sampled one, so the sample's cluster
/// count holds for the whole list. One linear pass over at most
/// `MAX_CLUSTER_BYTES` of items and separators (which also bounds the number of
/// empty items); a larger list is reported as not covered.
fn sample_covers_all_values(items: &[&str], sample: &[&str]) -> bool {
    if joined_bytes(items) > MAX_CLUSTER_BYTES {
        return false;
    }
    let sampled_values: HashSet<&str> = sample.iter().copied().collect();
    items.iter().all(|item| sampled_values.contains(item))
}

/// Longest prefix of `s` that fits in `max_bytes` without splitting a
/// UTF-8 character.
fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Total bytes of all items, saturating so an enormous list cannot overflow.
fn total_bytes(items: &[&str]) -> usize {
    items
        .iter()
        .fold(0usize, |acc, s| acc.saturating_add(s.len()))
}

/// Bytes of `items.join("\n")`: item text plus the separators between items.
fn joined_bytes(items: &[&str]) -> usize {
    total_bytes(items).saturating_add(items.len().saturating_sub(1))
}

fn should_validate_with_zlib(items: &[&str]) -> bool {
    joined_bytes(items) <= MAX_CLUSTER_BYTES
}

/// Largest shared byte cap whose `sum(min(len_i, cap))` fits the byte budget.
fn shared_byte_cap(lengths: &[usize]) -> usize {
    let mut lo = 0usize;
    let mut hi = MAX_SIMHASH_ITEM_BYTES;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let total = lengths
            .iter()
            .fold(0usize, |acc, &len| acc.saturating_add(len.min(mid)));
        if total <= MAX_CLUSTER_BYTES {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Byte-capped view of the sampled items used by simhash clustering and the
/// bigram curve. Within the caps (`<= MAX_SIMHASH_ITEM_BYTES` per item and
/// `<= MAX_CLUSTER_BYTES` total) items are never truncated below the per-item
/// cap. Over budget, one shared cap is applied uniformly so identical strings
/// always get identical views; `truncated` records whether any item lost
/// bytes.
struct BoundedItems<'a> {
    items: Vec<&'a str>,
    truncated: bool,
}

fn bounded_items<'a>(sample: &[&'a str]) -> BoundedItems<'a> {
    let lengths: Vec<usize> = sample.iter().map(|s| s.len()).collect();
    let capped_total = lengths.iter().fold(0usize, |acc, &len| {
        acc.saturating_add(len.min(MAX_SIMHASH_ITEM_BYTES))
    });
    let cap = if capped_total <= MAX_CLUSTER_BYTES {
        MAX_SIMHASH_ITEM_BYTES
    } else {
        shared_byte_cap(&lengths)
    };
    let items: Vec<&'a str> = sample.iter().map(|&s| truncate_utf8(s, cap)).collect();
    let truncated = sample
        .iter()
        .zip(items.iter())
        .any(|(orig, view)| view.len() < orig.len());
    BoundedItems { items, truncated }
}

/// Fingerprints for the sampled items (bounded by [`bounded_items`]).
fn sample_fingerprints(sample: &[&str]) -> Vec<u64> {
    bounded_items(sample)
        .items
        .iter()
        .map(|s| simhash(s))
        .collect()
}

/// Verify that bounded-view clusters really are duplicate full items.
///
/// Returns the proven cluster count, or `None` when full items differ beyond
/// the retained prefix or more than three clusters appear.
fn verified_cluster_count(full: &[&str], fingerprints: &[u64], threshold: u32) -> Option<usize> {
    debug_assert_eq!(full.len(), fingerprints.len());
    let mut reps: Vec<u64> = Vec::new();
    let mut rep_full: Vec<&str> = Vec::new();
    for (&fp, &item) in fingerprints.iter().zip(full) {
        if let Some(ci) = reps
            .iter()
            .position(|&rep| hamming_distance(fp, rep) <= threshold)
        {
            if item != rep_full[ci] {
                return None;
            }
        } else {
            if reps.len() == 3 {
                return None;
            }
            reps.push(fp);
            rep_full.push(item);
        }
    }
    Some(reps.len())
}

/// Map a 1-indexed knee position in the evenly spaced sample back onto the
/// full item list using the same endpoint-preserving spacing as
/// [`sample_items`].
fn scale_sample_knee(knee: usize, total_items: usize, sample_len: usize) -> usize {
    if total_items <= sample_len || sample_len <= 1 || knee <= 1 {
        return knee.min(total_items);
    }
    let scaled = ((knee as u128 - 1) * (total_items as u128 - 1)) / (sample_len as u128 - 1) + 1;
    (scaled as usize).min(total_items)
}

/// Extract one disjoint bit chunk of a fingerprint for LSH bucketing.
#[inline]
fn chunk_key(fp: u64, chunk: usize, chunks: usize) -> u64 {
    let start = (chunk * 64) / chunks;
    let end = ((chunk + 1) * 64) / chunks;
    let width = end - start;
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    (fp >> start) & mask
}

/// Greedy SimHash clustering over precomputed fingerprints.
///
/// Uses exact multi-index hashing: partitioning the 64 bits into
/// `threshold + 1` disjoint chunks means two fingerprints within `threshold`
/// Hamming distance must agree exactly on at least one chunk, so a bucket
/// lookup finds every match without comparing against every cluster. Stops as
/// soon as `max_clusters` is exceeded and returns that count (limit + 1).
fn count_clusters(fingerprints: &[u64], threshold: u32, max_clusters: Option<usize>) -> usize {
    if fingerprints.is_empty() {
        return 0;
    }
    if threshold >= 64 {
        return 1;
    }

    let chunks = threshold as usize + 1;
    let mut buckets: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
    let mut clusters: Vec<u64> = Vec::new();
    // Generation stamp dedupes a cluster that matches several chunks of the
    // same fingerprint.
    let mut checked = vec![0usize; fingerprints.len()];

    for (idx, &fp) in fingerprints.iter().enumerate() {
        let generation = idx + 1;
        let mut matched = false;
        'chunks: for chunk in 0..chunks {
            let key = (chunk, chunk_key(fp, chunk, chunks));
            if let Some(bucket) = buckets.get(&key) {
                for &ci in bucket {
                    if checked[ci] == generation {
                        continue;
                    }
                    checked[ci] = generation;
                    if hamming_distance(fp, clusters[ci]) <= threshold {
                        matched = true;
                        break 'chunks;
                    }
                }
            }
        }
        if !matched {
            let ci = clusters.len();
            clusters.push(fp);
            for chunk in 0..chunks {
                buckets
                    .entry((chunk, chunk_key(fp, chunk, chunks)))
                    .or_default()
                    .push(ci);
            }
            if max_clusters.is_some_and(|limit| clusters.len() > limit) {
                return clusters.len();
            }
        }
    }

    clusters.len()
}

/// Count items with distinct content via SimHash + greedy clustering.
///
/// Direct port of `count_unique_simhash` (Python `adaptive_sizer.py:222-252`).
/// Two items cluster together when their fingerprints are within
/// `threshold` Hamming distance. Items and bytes fed to clustering are
/// bounded (`MAX_CLUSTER_ITEMS`, `MAX_CLUSTER_BYTES`); inputs within those
/// bounds produce the exact count.
pub fn count_unique_simhash(items: &[&str], threshold: u32) -> usize {
    let sample = sample_items(items);
    let fingerprints = sample_fingerprints(&sample);
    count_clusters(&fingerprints, threshold, None)
}

/// zlib-based compression-ratio validation of the chosen `k`.
///
/// Direct port of `_validate_with_zlib` (Python `adaptive_sizer.py:255-308`).
/// If the subset `items[..k]` compresses *much* better than the full
/// set, the subset is missing diversity → bump `k` by 20%.
///
/// `tolerance` is the maximum allowed ratio difference (Python default
/// 0.15 = 15%).
pub fn validate_with_zlib(items: &[&str], k: usize, max_k: usize, tolerance: f64) -> usize {
    if k >= items.len() || k >= max_k {
        return k;
    }

    let full_text = items.join("\n");
    let subset_text = items[..k].join("\n");

    // Skip validation for very small content (zlib overhead dominates).
    if full_text.len() < 200 {
        return k;
    }

    let full_compressed = zlib_compressed_len(full_text.as_bytes());
    let subset_compressed = zlib_compressed_len(subset_text.as_bytes());

    let full_ratio = if !full_text.is_empty() {
        full_compressed as f64 / full_text.len() as f64
    } else {
        1.0
    };
    let subset_ratio = if !subset_text.is_empty() {
        subset_compressed as f64 / subset_text.len() as f64
    } else {
        1.0
    };

    let ratio_diff = (full_ratio - subset_ratio).abs();

    if ratio_diff > tolerance {
        // Subset compresses much better than full → bump k by 20%.
        let adjusted = ((k as f64) * 1.2) as usize;
        return adjusted.min(max_k);
    }

    k
}

/// Compress `bytes` with zlib level=1 and return the output length.
///
/// Wraps `flate2::ZlibEncoder` at `Compression::fast()` (level 1).
/// Mirrors Python's `len(zlib.compress(data, level=1))`. miniz_oxide
/// (default flate2 backend) produces DEFLATE streams of similar length
/// to CPython's libz at level 1 — small per-byte drift is absorbed by
/// the 15% ratio-diff tolerance in `validate_with_zlib`.
fn zlib_compressed_len(bytes: &[u8]) -> usize {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    // Writes are infallible for an in-memory Vec.
    encoder.write_all(bytes).expect("in-memory write");
    let compressed = encoder.finish().expect("flush");
    compressed.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diverse_items(n: usize) -> Vec<String> {
        (0..n)
            .map(|i| {
                format!(
                    "item-{i}-{:x}",
                    (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                )
            })
            .collect()
    }

    fn reference_unique_count(items: &[&str], threshold: u32) -> usize {
        let mut clusters: Vec<u64> = Vec::new();
        for &item in items {
            let fp = simhash(item);
            if !clusters
                .iter()
                .any(|&rep| hamming_distance(fp, rep) <= threshold)
            {
                clusters.push(fp);
            }
        }
        clusters.len()
    }

    fn diverse_cjk_items(count: usize, chars_per_item: usize) -> Vec<String> {
        let alphabet: Vec<char> = "数据库连接失败成功配置服务请求响应结果状态"
            .chars()
            .collect();
        (0..count)
            .map(|seed| {
                let mut state = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut out = String::with_capacity(chars_per_item * 3);
                for _ in 0..chars_per_item {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    out.push(alphabet[((state >> 33) as usize) % alphabet.len()]);
                }
                out
            })
            .collect()
    }

    fn pseudo_random_ascii(len: usize, seed: u64) -> String {
        let mut state = seed;
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((b'a' + ((state >> 33) % 26) as u8) as char);
        }
        out
    }

    // ---------- simhash (verified against Python reference) ----------

    #[test]
    fn simhash_empty_string() {
        // md5("")[:16] = "d41d8cd98f00b204"
        assert_eq!(simhash(""), 0xd41d8cd98f00b204);
    }

    #[test]
    fn simhash_single_char() {
        // md5("a")[:16] = "0cc175b9c0f1b6a8"
        assert_eq!(simhash("a"), 0x0cc175b9c0f1b6a8);
    }

    #[test]
    fn simhash_short_strings() {
        // For n <= 3, single iteration; fp = md5(text)[:16] as u64.
        assert_eq!(simhash("ab"), 0x187ef4436122d1cc);
        assert_eq!(simhash("abc"), 0x900150983cd24fb0);
    }

    #[test]
    fn simhash_n_eq_4_single_iteration() {
        // n=4: max(1, 4-3)=1, single iteration on full string.
        assert_eq!(simhash("abcd"), 0xe2fc714c4727ee93);
    }

    #[test]
    fn simhash_multi_window() {
        // n>=5 → bit voting from multiple grams.
        assert_eq!(simhash("hello"), 0x0209020130100020);
        assert_eq!(simhash("hello world"), 0x4681260120120222);
    }

    #[test]
    fn simhash_unicode_codepoint_iteration() {
        // "café" is 4 codepoints — should iterate once on the full string,
        // hash md5 of UTF-8 bytes (5 bytes for é=2 bytes).
        assert_eq!(simhash("café"), 0x07117fe4a1ebd544);
    }

    #[test]
    fn simhash_lowercases_input() {
        // Python lowercases before hashing.
        assert_eq!(simhash("ABC"), simhash("abc"));
        assert_eq!(simhash("Hello"), simhash("hello"));
    }

    #[test]
    fn simhash_longer_text() {
        assert_eq!(simhash("The quick brown fox jumps"), 0x30875e2639b3cb98);
    }

    // ---------- hamming_distance ----------

    #[test]
    fn hamming_distance_zero_identical() {
        assert_eq!(hamming_distance(0, 0), 0);
        assert_eq!(hamming_distance(0xff, 0xff), 0);
    }

    #[test]
    fn hamming_distance_basic() {
        assert_eq!(hamming_distance(0b0000, 0b1111), 4);
        assert_eq!(hamming_distance(0b1010, 0b0101), 4);
        assert_eq!(hamming_distance(0b1100, 0b1010), 2);
    }

    #[test]
    fn hamming_distance_full_64_bits() {
        assert_eq!(hamming_distance(u64::MAX, 0), 64);
    }

    // ---------- count_unique_simhash ----------

    #[test]
    fn count_unique_simhash_empty() {
        assert_eq!(count_unique_simhash(&[], 3), 0);
    }

    #[test]
    fn count_unique_simhash_all_identical() {
        let items = ["abc", "abc", "abc"];
        assert_eq!(count_unique_simhash(&items, 3), 1);
    }

    #[test]
    fn count_unique_simhash_diverse_items() {
        // Three sentences with very different bigram coverage — should
        // simhash to fingerprints with Hamming > 3.
        let items = [
            "the cat sat on the mat",
            "the dog ran in the park",
            "a fish swam in the sea",
        ];
        assert_eq!(count_unique_simhash(&items, 3), 3);
    }

    #[test]
    fn count_unique_simhash_threshold_groups_near_dupes() {
        // Same fingerprint distance — well under threshold.
        let items = ["abc", "abc"];
        assert_eq!(count_unique_simhash(&items, 0), 1);
    }

    #[test]
    fn count_clusters_handles_near_duplicates_across_chunks() {
        // 0b111 is Hamming distance 3 from 0 (matched), 0b1111 is distance 4
        // (new cluster). The match shares the upper chunks of 0, so the
        // bucketed lookup must find it.
        let fingerprints = [0u64, 0b111, 0b1111];
        assert_eq!(count_clusters(&fingerprints, 3, None), 2);
    }

    #[test]
    fn count_clusters_stops_after_fourth_cluster() {
        let fingerprints = [
            0u64,
            u64::MAX,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_0F0F_0F0F_0F0F,
        ];
        assert_eq!(count_clusters(&fingerprints, 3, Some(3)), 4);
        assert_eq!(count_clusters(&fingerprints, 3, None), 5);
    }

    #[test]
    fn count_clusters_threshold_boundaries() {
        // Distance 3: outside threshold 2, inside threshold 3.
        assert_eq!(count_clusters(&[0, 0b111], 2, None), 2);
        assert_eq!(count_clusters(&[0, 0b111], 3, None), 1);
        // Distance 4: outside threshold 3, inside threshold 4.
        assert_eq!(count_clusters(&[0, 0b1111], 3, None), 2);
        assert_eq!(count_clusters(&[0, 0b1111], 4, None), 1);
        // Threshold 0 only groups exact duplicates.
        assert_eq!(count_clusters(&[7, 7, 6], 0, None), 2);
        // Threshold 64 matches every non-empty fingerprint to the first.
        assert_eq!(count_clusters(&[0, u64::MAX, 7], 64, None), 1);
    }

    #[test]
    fn count_unique_simhash_bounds_large_item_lists() {
        let items = diverse_items(5_000);
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        let count = count_unique_simhash(&refs, 3);
        assert_eq!(count, MAX_CLUSTER_ITEMS);
    }

    #[test]
    fn sample_fingerprints_does_not_truncate_within_total_budget() {
        // One 6 KB item plus 99 tiny items stays inside both caps: item bytes
        // must not be squeezed as if the list were over budget.
        let long = pseudo_random_ascii(6_000, 42);
        let old_cap = MAX_CLUSTER_BYTES / 100;
        assert_ne!(simhash(&long[..old_cap]), simhash(&long));
        let mut items = vec![long.clone()];
        for i in 0..99 {
            items.push(format!("tiny item {i}"));
        }
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        let expected: Vec<u64> = refs.iter().map(|s| simhash(s)).collect();
        let bounded = bounded_items(&refs);
        assert!(!bounded.truncated);
        assert_eq!(bounded.items, refs);
        assert_eq!(sample_fingerprints(&refs), expected);
        assert_eq!(
            count_unique_simhash(&refs, 3),
            reference_unique_count(&refs, 3)
        );
    }

    #[test]
    fn bounded_items_caps_oversized_sample() {
        let long = pseudo_random_ascii(MAX_SIMHASH_ITEM_BYTES * 4, 7);
        let sample = vec![long.as_str(); MAX_CLUSTER_ITEMS];
        let bounded = bounded_items(&sample);
        let total: usize = bounded.items.iter().map(|s| s.len()).sum();
        assert!(bounded.truncated);
        assert!(total <= MAX_CLUSTER_BYTES);
        assert!(bounded.items.iter().all(|s| !s.is_empty()));
    }

    #[test]
    fn shared_long_header_does_not_collapse_distinct_docs() {
        let header = "H".repeat(10 * 1024);
        let items: Vec<String> = (0..12)
            .map(|i| format!("{header}\nunique body document {i} payload {:x}", i * 7919))
            .collect();
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        assert!(total_bytes(&refs) <= MAX_CLUSTER_BYTES);
        let bounded = bounded_items(&refs);
        assert!(bounded.truncated);
        // Prefix agreement alone sees one cluster; compute_optimal_k must not
        // collapse the distinct bodies to minimum retention.
        assert_eq!(count_clusters(&sample_fingerprints(&refs), 3, None), 1);
        let k = compute_optimal_k(&refs, 1.0, 3, None);
        assert!(k > 3, "distinct docs collapsed to {k}");
        assert_eq!(k, 12);
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, Some(5)), 5);
    }

    #[test]
    fn repeated_long_records_share_uniform_cap() {
        let status = format!("status {}", "x".repeat(3072 - "status ".len()));
        assert_eq!(status.len(), 3072);
        let items: Vec<&str> = (0..200).flat_map(|_| [status.as_str(), "done"]).collect();
        let bounded = bounded_items(&items);
        assert!(bounded.truncated);
        let total: usize = bounded.items.iter().map(|s| s.len()).sum();
        assert!(total <= MAX_CLUSTER_BYTES);
        for i in 0..200 {
            assert_eq!(bounded.items[2 * i], bounded.items[0]);
            assert_eq!(bounded.items[2 * i + 1], bounded.items[1]);
        }
        // Full-content equality confirms the two real groups, so repeated
        // records still collapse instead of inflating the keep budget.
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 3);
    }

    #[test]
    fn scale_sample_knee_maps_endpoints() {
        assert_eq!(scale_sample_knee(1, 50_000, 2_000), 1);
        assert_eq!(scale_sample_knee(2_000, 50_000, 2_000), 50_000);
        assert_eq!(scale_sample_knee(1_000, 50_000, 2_000), 24_987);
        assert_eq!(scale_sample_knee(5, 10, 10), 5);
        assert_eq!(scale_sample_knee(1, 10, 10), 1);
    }

    #[test]
    fn large_in_cap_items_are_bounded_for_curve_and_validation() {
        // Nine ~600 KB CJK items exceed MAX_CLUSTER_BYTES overall while each
        // is within the item cap. Curve items must be prefix-capped and the
        // zlib validation must not join/compress the full multi-megabyte text.
        let items = diverse_cjk_items(9, 200_000);
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        assert!(total_bytes(&refs) > MAX_CLUSTER_BYTES);
        let bounded = bounded_items(&sample_items(&refs));
        assert!(bounded.truncated);
        let bounded_total: usize = bounded.items.iter().map(|s| s.len()).sum();
        assert!(bounded
            .items
            .iter()
            .all(|s| s.len() <= MAX_SIMHASH_ITEM_BYTES));
        assert!(bounded_total <= MAX_CLUSTER_BYTES);
        let k = compute_optimal_k(&refs, 1.0, 3, Some(5));
        assert!((3..=5).contains(&k), "k={k} out of range");
    }

    #[test]
    fn zlib_budget_counts_join_newlines() {
        let a = "a".repeat(MAX_CLUSTER_BYTES / 2);
        let b_len = MAX_CLUSTER_BYTES - a.len() - 1;
        let b = "b".repeat(b_len);
        let within = [a.as_str(), b.as_str()];
        assert_eq!(total_bytes(&within), MAX_CLUSTER_BYTES - 1);
        assert_eq!(joined_bytes(&within), MAX_CLUSTER_BYTES);
        assert!(should_validate_with_zlib(&within));

        let b_over = "b".repeat(b_len + 1);
        let over = [a.as_str(), b_over.as_str()];
        assert_eq!(total_bytes(&over), MAX_CLUSTER_BYTES);
        assert_eq!(joined_bytes(&over), MAX_CLUSTER_BYTES + 1);
        assert!(!should_validate_with_zlib(&over));
    }

    // ---------- compute_unique_bigram_curve ----------

    #[test]
    fn bigram_curve_distinct_words() {
        // ["the cat", "the dog", "a fish"] → [1, 2, 3]
        let items = ["the cat", "the dog", "a fish"];
        assert_eq!(compute_unique_bigram_curve(&items), vec![1, 2, 3]);
    }

    #[test]
    fn bigram_curve_single_word_dedup() {
        // ["hello", "world", "hello"] → [1, 2, 2]  (third "hello" dupes)
        let items = ["hello", "world", "hello"];
        assert_eq!(compute_unique_bigram_curve(&items), vec![1, 2, 2]);
    }

    #[test]
    fn bigram_curve_empty_string_contributes_one() {
        // ["", "a", "a b"] → [1, 2, 3]
        // "" → ("", "")
        // "a" → ("a", "")
        // "a b" → ("a", "b")
        let items = ["", "a", "a b"];
        assert_eq!(compute_unique_bigram_curve(&items), vec![1, 2, 3]);
    }

    #[test]
    fn bigram_curve_lowercases_for_dedup() {
        // "Hello" and "hello" should produce the same bigram.
        let items = ["Hello", "hello"];
        assert_eq!(compute_unique_bigram_curve(&items), vec![1, 1]);
    }

    #[test]
    fn bigram_curve_cjk_uses_char_bigrams() {
        // Spaceless CJK: char bigrams give a real coverage curve (was 1 per item).
        // "数据库连接失败" -> 数据,据库,库连,连接,接失,失败 = 6
        // "数据库连接成功" -> shares 4, adds 接成,成功 -> 6+2 = 8
        let items = ["数据库连接失败", "数据库连接成功"];
        assert_eq!(compute_unique_bigram_curve(&items), vec![6, 8]);
    }

    #[test]
    fn bigram_curve_cjk_single_char_is_unigram() {
        // a 1-char CJK item has no bigram -> (char, "")
        let items = ["中", "文"];
        assert_eq!(compute_unique_bigram_curve(&items), vec![1, 2]);
    }

    // ---------- find_knee ----------

    #[test]
    fn find_knee_too_short_is_none() {
        assert_eq!(find_knee(&[]), None);
        assert_eq!(find_knee(&[1]), None);
        assert_eq!(find_knee(&[1, 2]), None);
    }

    #[test]
    fn find_knee_flat_curve_returns_one() {
        // y_max == y_min → return 1 (Python literal).
        assert_eq!(find_knee(&[5, 5, 5, 5, 5]), Some(1));
    }

    #[test]
    fn find_knee_concave_curve() {
        // Reference computed via Python: [1,5,8,9,10,10,10,10,10] → 3
        assert_eq!(find_knee(&[1, 5, 8, 9, 10, 10, 10, 10, 10]), Some(3));
    }

    #[test]
    fn find_knee_linear_no_clear_knee() {
        // Diagonal curve → max_diff = 0 < 0.05 → None.
        assert_eq!(find_knee(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), None);
    }

    // ---------- validate_with_zlib ----------

    #[test]
    fn validate_zlib_passthrough_when_k_at_max() {
        // k >= len(items) → no adjustment.
        let items = ["a", "b", "c"];
        assert_eq!(validate_with_zlib(&items, 3, 10, 0.15), 3);
    }

    #[test]
    fn validate_zlib_passthrough_when_total_too_small() {
        // total bytes < 200 → skip validation (per Python).
        let items: [&str; 5] = ["short"; 5];
        assert_eq!(validate_with_zlib(&items, 2, 100, 0.15), 2);
    }

    #[test]
    fn validate_zlib_bumps_k_when_subset_undercompresses() {
        // Counterintuitive: 20 identical lines and 5 identical lines have
        // the same content redundancy, but zlib at level=1 compresses
        // longer redundant text more efficiently per byte. The validator
        // sees a ratio_diff > 0.15 between full and subset → bumps k by
        // 20%. Verified against Python: returns 6 for k=5.
        let items: [&str; 20] = ["the quick brown fox jumps over the lazy dog"; 20];
        let result = validate_with_zlib(&items, 5, 100, 0.15);
        assert_eq!(result, 6, "expected 1.2× bump from 5 to 6");
    }

    #[test]
    fn validate_zlib_passthrough_when_subset_representative() {
        // 20 diverse items with similar per-item compressibility — full
        // and subset get similar ratios → no bump.
        let many: Vec<String> = (0..20)
            .map(|i| {
                format!(
                    "entry id={} payload=item value with content for item number {}",
                    i, i
                )
            })
            .collect();
        let items: Vec<&str> = many.iter().map(|s| s.as_str()).collect();
        let result = validate_with_zlib(&items, 10, 100, 0.15);
        // With 10 of 20 diverse items, ratio_diff should stay under 0.15.
        // Pin to the equality observed; if zlib backend changes shift it,
        // we'll see a clean signal here.
        assert_eq!(result, 10, "expected passthrough for representative subset");
    }

    // ---------- compute_optimal_k (parity with Python) ----------

    #[test]
    fn compute_optimal_k_n_le_8_returns_n() {
        let items = ["a", "b", "c", "d", "e"];
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 5);
        assert_eq!(compute_optimal_k(&items, 1.0, 3, Some(3)), 3);
        assert_eq!(compute_optimal_k(&items, 1.0, 3, Some(5)), 5);
        assert_eq!(compute_optimal_k(&items, 1.0, 3, Some(10)), 5);
    }

    #[test]
    fn compute_optimal_k_low_diversity_returns_unique_count() {
        // 10 identical → unique=1 → max(min_k=3, 1) = 3.
        let items: [&str; 10] = ["abc"; 10];
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 3);
    }

    #[test]
    fn compute_optimal_k_all_unique_keeps_all() {
        // 20 distinct items, no knee, diversity_ratio=1.0 → keep ~100% → 20.
        let items: Vec<String> = (0..20)
            .map(|i| format!("unique item number {} with some long content", i))
            .collect();
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, None), 20);
    }

    /// Index the evenly spaced sample skips, for lists one over the item cap.
    fn unsampled_index(n: usize) -> usize {
        let names: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        let sampled: HashSet<&str> = sample_items(&refs).into_iter().collect();
        refs.iter().position(|s| !sampled.contains(s)).unwrap()
    }

    #[test]
    fn identical_items_keep_the_minimum_on_both_sides_of_the_sample_cap() {
        for n in [MAX_CLUSTER_ITEMS, MAX_CLUSTER_ITEMS + 1, 50_000] {
            let items = vec!["done"; n];
            assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 3, "n={n}");
            assert_eq!(compute_optimal_k(&items, 1.0, 3, Some(15)), 3, "n={n}");
        }
    }

    #[test]
    fn few_repeated_values_keep_the_minimum_on_both_sides_of_the_sample_cap() {
        let values = [
            "done",
            "connection refused by upstream",
            "skipped: no changes",
        ];
        for n in [MAX_CLUSTER_ITEMS, MAX_CLUSTER_ITEMS + 1, 20_000] {
            let items: Vec<&str> = (0..n).map(|i| values[i % 3]).collect();
            assert_eq!(compute_optimal_k(&items, 1.0, 2, None), 3, "n={n}");
        }
    }

    #[test]
    fn several_repeated_values_size_alike_on_both_sides_of_the_sample_cap() {
        // More than three clusters skips the fast path, so the knee decides.
        let values = [
            "done",
            "connection refused by upstream",
            "skipped: no changes",
            "retry scheduled in 30 seconds",
            "FATAL: disk full on node 7",
        ];
        for n in [MAX_CLUSTER_ITEMS, MAX_CLUSTER_ITEMS + 1, 20_000] {
            let items: Vec<&str> = (0..n).map(|i| values[i % 5]).collect();
            assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 6, "n={n}");
        }
    }

    #[test]
    fn a_distinct_record_the_sample_missed_keeps_the_conservative_size() {
        // At the cap every item is sampled, so the odd record is counted.
        let mut items = vec!["done"; MAX_CLUSTER_ITEMS];
        items[MAX_CLUSTER_ITEMS - 2] = "FATAL: disk full on node 7";
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 3);

        // One over the cap the sample skips it and would report one cluster.
        let n = MAX_CLUSTER_ITEMS + 1;
        let mut items = vec!["done"; n];
        items[unsampled_index(n)] = "FATAL: disk full on node 7";
        assert_eq!(count_unique_simhash(&items, 3), 1);
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), n);
        assert_eq!(compute_optimal_k(&items, 1.0, 3, Some(15)), 15);
    }

    #[test]
    fn the_full_list_duplicate_check_stays_inside_the_byte_budget() {
        // Items plus separators exactly fill the budget, then go one over.
        let width = 128;
        let at_budget = vec!["x".repeat(width - 1); MAX_CLUSTER_BYTES / width];
        let mut refs: Vec<&str> = at_budget.iter().map(|s| s.as_str()).collect();
        assert!(refs.len() > MAX_CLUSTER_ITEMS);
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, None), 3);
        refs.extend(["x", "x"]);
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, None), refs.len());

        // Empty strings carry no text; their count alone must use up budget.
        let empty = vec![""; MAX_CLUSTER_BYTES + 2];
        assert_eq!(compute_optimal_k(&empty, 1.0, 3, None), empty.len());
    }

    #[test]
    fn sampled_items_differing_past_the_simhash_cap_stay_conservative() {
        let header = "H".repeat(MAX_SIMHASH_ITEM_BYTES);
        let (first, second) = (format!("{header} first"), format!("{header} second"));
        let mut items = vec![header.as_str(); MAX_CLUSTER_ITEMS + 1];
        for item in items.iter_mut().skip(1) {
            *item = "H";
        }
        items[0] = &first;
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 3);
        items[1] = &second;
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), items.len());
    }

    #[test]
    fn compute_optimal_k_bounds_work_on_huge_distinct_lists() {
        // Before sampling, every distinct pair was compared from an
        // uncapped list and every item was fingerprinted: O(N²) CPU.
        let items = diverse_items(50_000);
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        let k = compute_optimal_k(&refs, 1.0, 3, None);
        assert!(k >= refs.len() / 2, "k={k} collapsed on diverse input");
        assert!(k <= refs.len());
    }

    #[test]
    fn compute_optimal_k_respects_max_k() {
        let items: Vec<String> = (0..20).map(|i| format!("item {}", i)).collect();
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        let k = compute_optimal_k(&refs, 1.0, 3, Some(10));
        assert!(k <= 10, "k={} should be ≤ max_k=10", k);
    }

    #[test]
    fn compute_optimal_k_respects_min_k() {
        // Force a path that would return fewer than min_k by pinning
        // tons of identical items + high min_k.
        let items: [&str; 20] = ["abc"; 20];
        let k = compute_optimal_k(&items, 1.0, 5, None);
        assert_eq!(k, 5);
    }

    #[test]
    fn compute_optimal_k_bias_keeps_more() {
        // Higher bias should give >= the unbiased k.
        let items: Vec<String> = (0..30).map(|i| format!("item content {}", i)).collect();
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        let k_low = compute_optimal_k(&refs, 0.7, 3, None);
        let k_mid = compute_optimal_k(&refs, 1.0, 3, None);
        let k_high = compute_optimal_k(&refs, 1.5, 3, None);
        assert!(
            k_low <= k_mid,
            "bias 0.7 → {} should be ≤ bias 1.0 → {}",
            k_low,
            k_mid
        );
        assert!(
            k_mid <= k_high,
            "bias 1.0 → {} should be ≤ bias 1.5 → {}",
            k_mid,
            k_high
        );
    }
}
