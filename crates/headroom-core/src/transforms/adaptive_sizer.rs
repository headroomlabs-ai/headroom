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

/// Maximum number of distinct items fingerprinted for similarity clustering.
const MAX_CLUSTER_ITEMS: usize = 2_000;

/// Maximum total bytes of distinct items hashed and split into bigrams, and of
/// joined text compressed by the zlib check.
const MAX_CLUSTER_BYTES: usize = 512 * 1024;

/// Above this length a shared header can outvote everything else in a
/// [`simhash`], so near-duplicate clusters of such items are not trusted.
const MAX_SIMHASH_ITEM_BYTES: usize = 8 * 1024;

/// Compute the optimal number of items to keep via information saturation.
///
/// Direct port of `compute_optimal_k` (Python `adaptive_sizer.py:27-106`).
///
/// Exact duplicates are collapsed first, in one linear pass, and only the
/// distinct items are hashed, clustered and split into bigrams. Duplicates never
/// change the cluster count or add bigrams, so the result equals running the
/// algorithm on every item. When the distinct items exceed `MAX_CLUSTER_ITEMS`
/// or `MAX_CLUSTER_BYTES`, nothing is estimated: the caller's whole budget is
/// kept. Either way the result is never smaller than the uncapped algorithm's.
///
/// # Arguments
///
/// - `items`: string representations of items in importance order.
/// - `bias`: multiplier on the knee point (>1 = keep more, <1 = compress
///   harder).
/// - `min_k`: lower bound on the return value, unless `max_k` is smaller.
/// - `max_k`: hard upper bound, also over `min_k`; `None` means "no cap"
///   (i.e. up to `items.len()`).
pub fn compute_optimal_k(items: &[&str], bias: f64, min_k: usize, max_k: Option<usize>) -> usize {
    let n = items.len();
    let effective_max = max_k.unwrap_or(n);
    let min_k = min_k.min(effective_max);

    // Tier 1: fast path.
    if n <= 8 {
        return n.min(effective_max);
    }

    let Some(distinct) = distinct_items(items) else {
        return min_k.max(n).min(effective_max);
    };
    let fingerprints: Vec<u64> = distinct.values.iter().map(|s| simhash(s)).collect();
    let unique_count = count_clusters(&fingerprints, 3);

    // Near-total redundancy: at most 3 unique groups → keep that many.
    if unique_count <= 3 {
        let has_long_item = distinct
            .values
            .iter()
            .any(|s| s.len() > MAX_SIMHASH_ITEM_BYTES);
        let keep = if has_long_item && distinct.values.len() > 3 {
            n
        } else {
            unique_count
        };
        return min_k.max(keep).min(effective_max);
    }

    // Tier 2: Kneedle on bigram-coverage curve. A duplicate adds no bigrams, so
    // each item's point is the curve of the distinct items seen up to it.
    let distinct_curve = compute_unique_bigram_curve(&distinct.values);
    let curve: Vec<usize> = distinct
        .seen_by_item
        .iter()
        .map(|&seen| distinct_curve[seen - 1])
        .collect();
    let mut knee = find_knee(&curve);

    // Diversity ratio: fraction of items that are genuinely unique.
    let diversity_ratio = unique_count as f64 / n as f64;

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

    // Tier 3: zlib-ratio validation. Joining and compressing untrusted
    // multi-megabyte text is its own amplification path, so over the byte
    // budget take the 20% bump the check could have asked for.
    k = if joined_bytes(items) <= MAX_CLUSTER_BYTES {
        validate_with_zlib(items, k, effective_max, 0.15)
    } else {
        ((k as f64 * 1.2) as usize).min(effective_max)
    };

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

/// The distinct items of a list, in first-occurrence order.
struct DistinctItems<'a> {
    values: Vec<&'a str>,
    /// For each item of the list, how many distinct values were seen up to and
    /// including it.
    seen_by_item: Vec<usize>,
}

/// Collapse exact duplicates in one linear pass, or `None` once the distinct
/// items exceed `MAX_CLUSTER_ITEMS` or `MAX_CLUSTER_BYTES`.
fn distinct_items<'a>(items: &[&'a str]) -> Option<DistinctItems<'a>> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut values: Vec<&'a str> = Vec::new();
    let mut seen_by_item = Vec::with_capacity(items.len());
    let mut bytes = 0usize;
    for &item in items {
        if !seen.contains(item) {
            bytes = bytes.saturating_add(item.len());
            if values.len() == MAX_CLUSTER_ITEMS || bytes > MAX_CLUSTER_BYTES {
                return None;
            }
            seen.insert(item);
            values.push(item);
        }
        seen_by_item.push(values.len());
    }
    Some(DistinctItems {
        values,
        seen_by_item,
    })
}

/// Bytes of `items.join("\n")`: item text plus the separators between items.
fn joined_bytes(items: &[&str]) -> usize {
    let separators = items.len().saturating_sub(1);
    items
        .iter()
        .fold(separators, |acc, s| acc.saturating_add(s.len()))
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
/// lookup finds every match without comparing against every cluster.
fn count_clusters(fingerprints: &[u64], threshold: u32) -> usize {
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
        }
    }

    clusters.len()
}

/// Count items with distinct content via SimHash + greedy clustering.
///
/// Direct port of `count_unique_simhash` (Python `adaptive_sizer.py:222-252`).
/// Two items cluster together when their fingerprints are within
/// `threshold` Hamming distance. Every item is hashed, so callers bound the input.
pub fn count_unique_simhash(items: &[&str], threshold: u32) -> usize {
    let fingerprints: Vec<u64> = items.iter().map(|s| simhash(s)).collect();
    count_clusters(&fingerprints, threshold)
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
        assert_eq!(count_clusters(&fingerprints, 3), 2);
    }

    #[test]
    fn count_clusters_threshold_boundaries() {
        // Distance 3: outside threshold 2, inside threshold 3.
        assert_eq!(count_clusters(&[0, 0b111], 2), 2);
        assert_eq!(count_clusters(&[0, 0b111], 3), 1);
        // Distance 4: outside threshold 3, inside threshold 4.
        assert_eq!(count_clusters(&[0, 0b1111], 3), 2);
        assert_eq!(count_clusters(&[0, 0b1111], 4), 1);
        // Threshold 0 only groups exact duplicates.
        assert_eq!(count_clusters(&[7, 7, 6], 0), 2);
        // Threshold 64 matches every non-empty fingerprint to the first.
        assert_eq!(count_clusters(&[0, u64::MAX, 7], 64), 1);
    }

    #[test]
    fn shared_long_header_does_not_collapse_distinct_docs() {
        let header = "H".repeat(10 * 1024);
        let items: Vec<String> = (0..12)
            .map(|i| format!("{header}\nunique body document {i} payload {:x}", i * 7919))
            .collect();
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        // The header outvotes the bodies, so clustering sees one group;
        // compute_optimal_k must not collapse distinct documents to it.
        assert_eq!(count_unique_simhash(&refs, 3), 1);
        let k = compute_optimal_k(&refs, 1.0, 3, None);
        assert!(k > 3, "distinct docs collapsed to {k}");
        assert_eq!(k, 12);
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, Some(5)), 5);
    }

    #[test]
    fn repeated_long_records_collapse() {
        // Over the byte budget in total, but only two distinct records.
        let status = format!("status {}", "x".repeat(MAX_SIMHASH_ITEM_BYTES));
        let items: Vec<&str> = (0..200).flat_map(|_| [status.as_str(), "done"]).collect();
        assert!(joined_bytes(&items) > MAX_CLUSTER_BYTES);
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), 3);
    }

    #[test]
    fn distinct_text_over_the_byte_budget_keeps_the_caller_budget() {
        // Nine ~600 KB CJK items: none of the text is hashed or compressed.
        let items = diverse_cjk_items(9, 200_000);
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        assert!(distinct_items(&refs).is_none());
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, Some(5)), 5);
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, None), 9);
    }

    #[test]
    fn joined_bytes_counts_the_separators() {
        assert_eq!(joined_bytes(&[]), 0);
        assert_eq!(joined_bytes(&["ab", "", "c"]), "ab\n\nc".len());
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
    fn one_distinct_record_counts_wherever_it_sits() {
        for n in [MAX_CLUSTER_ITEMS, MAX_CLUSTER_ITEMS + 1, 4_000] {
            for at in [1, n / 2, n - 2] {
                let mut items = vec!["done"; n];
                items[at] = "FATAL: disk full on node 7";
                assert_eq!(compute_optimal_k(&items, 1.0, 1, None), 2, "n={n} at={at}");
            }
        }
    }

    #[test]
    fn distinct_items_stop_at_the_item_and_byte_caps() {
        let numbered: Vec<String> = (0..=MAX_CLUSTER_ITEMS).map(|i| i.to_string()).collect();
        let mut refs: Vec<&str> = numbered.iter().map(|s| s.as_str()).collect();
        assert!(distinct_items(&refs).is_none());
        assert_eq!(compute_optimal_k(&refs, 1.0, 3, None), refs.len());
        *refs.last_mut().unwrap() = "0"; // back to exactly the cap, plus a repeat
        let distinct = distinct_items(&refs).unwrap();
        assert_eq!(distinct.values.len(), MAX_CLUSTER_ITEMS);
        assert_eq!(distinct.seen_by_item.len(), refs.len());

        // Repeats are free; one distinct byte too many is not.
        let half = "a".repeat(MAX_CLUSTER_BYTES / 2);
        let other = "b".repeat(MAX_CLUSTER_BYTES / 2);
        let mut refs = vec![half.as_str(), &other, &half, &other];
        assert_eq!(distinct_items(&refs).unwrap().seen_by_item, [1, 2, 2, 2]);
        refs.push("c");
        assert!(distinct_items(&refs).is_none());
    }

    /// The algorithm without any caps: every item hashed, compared and measured.
    fn uncapped_optimal_k(items: &[&str], bias: f64, min_k: usize, max_k: Option<usize>) -> usize {
        let n = items.len();
        let effective_max = max_k.unwrap_or(n);
        let min_k = min_k.min(effective_max);
        if n <= 8 {
            return n.min(effective_max);
        }
        let unique = reference_unique_count(items, 3);
        if unique <= 3 {
            return min_k.max(unique).min(effective_max);
        }
        let diversity = unique as f64 / n as f64;
        let floor = min_k.max((n as f64 * (0.3 + 0.7 * diversity)) as usize);
        let knee = match find_knee(&compute_unique_bigram_curve(items)) {
            None => floor,
            Some(k) if diversity > 0.7 => k.max(floor),
            Some(k) => k,
        };
        let k = min_k.max((knee as f64 * bias) as usize).min(effective_max);
        let k = validate_with_zlib(items, k, effective_max, 0.15);
        min_k.max(k.min(effective_max))
    }

    /// `(a, b, c)` where `b` clusters with `a` and with `c`, but `a` and `c` do
    /// not cluster: which one comes first decides between one and two clusters.
    fn order_sensitive_values() -> (String, String, String) {
        let base = pseudo_random_ascii(600, 11);
        let edited = |at: usize| format!("{}#{}", &base[..at], &base[at + 1..]);
        let near: Vec<String> = (0..base.len()).map(edited).collect();
        let hashes: Vec<u64> = near.iter().map(|s| simhash(s)).collect();
        let base_hash = simhash(&base);
        for (i, &a) in hashes.iter().enumerate() {
            for (j, &c) in hashes.iter().enumerate().skip(i + 1) {
                if hamming_distance(a, base_hash) <= 3
                    && hamming_distance(c, base_hash) <= 3
                    && hamming_distance(a, c) > 3
                {
                    return (near[i].clone(), base, near[j].clone());
                }
            }
        }
        panic!("no order-sensitive triple in the generated text");
    }

    #[test]
    fn first_occurrence_order_decides_the_cluster_count() {
        // Three clusters when `b` comes first, four when `a` does. `a` is first
        // at index 1, which an evenly spaced sample of 4,000 rows would skip.
        let (a, b, c) = order_sensitive_values();
        let mut items = vec!["ready"; 4_000];
        items[1] = &a;
        items[2] = &b;
        items[4] = &c;
        items[6] = "connection refused by upstream";
        items[2_000] = &a;
        let expected = uncapped_optimal_k(&items, 1.0, 3, None);
        assert!(expected > 3);
        assert_eq!(compute_optimal_k(&items, 1.0, 3, None), expected);
    }

    #[test]
    fn the_callers_cap_wins_over_a_larger_minimum_on_every_path() {
        let numbered: Vec<String> = (0..=MAX_CLUSTER_ITEMS)
            .map(|i| format!("job {i} finished"))
            .collect();
        let numbered: Vec<&str> = numbered.iter().map(|s| s.as_str()).collect();
        let paths = [
            ("few items", numbered[..8].to_vec()),
            ("near-duplicates", vec!["done"; 100]),
            ("knee", numbered[..500].to_vec()),
            ("over the item cap", numbered.clone()),
        ];
        for (path, items) in &paths {
            assert_eq!(compute_optimal_k(items, 0.7, 5, Some(4)), 4, "{path}");
            assert_eq!(uncapped_optimal_k(items, 0.7, 5, Some(4)), 4, "{path}");
        }
        // With no cap the list itself is the limit.
        assert_eq!(compute_optimal_k(&numbered[..9], 1.0, 10, None), 9);
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(96))]

        /// Above the item cap the size is never smaller than the uncapped
        /// algorithm's, and equal to it while the distinct values fit the caps.
        #[test]
        fn capped_size_is_never_less_conservative_than_uncapped(
            n in MAX_CLUSTER_ITEMS - 5..MAX_CLUSTER_ITEMS + 60,
            pool in 1usize..12,
            numbered_every in proptest::option::of(1usize..40),
            picks in proptest::collection::vec(0usize..12, 1..80),
            tail in 0usize..12,
            bias in proptest::sample::select(vec![0.7, 1.0, 1.5]),
            min_k in proptest::sample::select(vec![3usize, 5, 10]),
            max_k in proptest::sample::select(vec![None, Some(4usize), Some(15), Some(100)]),
        ) {
            let base = pseudo_random_ascii(60, 5);
            let values = [
                "ready".to_string(),
                "moved".to_string(),
                "connection refused by upstream".to_string(),
                base.clone(),
                format!("{base}."),
                format!("{base}, retry"),
                format!("#{}", &base[1..]),
                format!("{}#", &base[..59]),
                "skipped: no changes".to_string(),
                "READY".to_string(),
                String::new(),
                "FATAL: disk full on node 7".to_string(),
            ];
            let owned: Vec<String> = (0..n)
                .map(|i| match numbered_every {
                    Some(step) if i % step == 0 => format!("job {i} finished"),
                    // Varied head, then one value: distinct rows sit anywhere.
                    _ if i < 200 => values[picks[i % picks.len()] % pool].clone(),
                    _ => values[tail % pool].clone(),
                })
                .collect();
            let items: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
            let distinct = items.iter().collect::<HashSet<_>>().len();
            let uncapped = uncapped_optimal_k(&items, bias, min_k, max_k);
            let k = compute_optimal_k(&items, bias, min_k, max_k);
            proptest::prop_assert!(k >= uncapped, "n={} kept {} < {}", n, k, uncapped);
            if distinct <= MAX_CLUSTER_ITEMS {
                proptest::prop_assert_eq!(k, uncapped);
            }
        }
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
