//! Two universal crushers for non-dict-array JSON shapes.
//!
//! Direct ports from `headroom/transforms/smart_crusher.py`:
//!
//! - `crush_string_array`  ← `_crush_string_array`  (line 2727)
//! - `crush_number_array`  ← `_crush_number_array`  (line 2810) — has BUG #1
//!
//! Each takes a `&SmartCrusherConfig`, a `bias` multiplier, and returns
//! `(crushed_items, strategy_string)`. Schema-preserving: the output
//! contains only items/values from the original; no generated text or
//! summary objects sneak in.
//!
//! `_crush_array` (the dict-array orchestrator) and `_crush_mixed_array`
//! (the type-grouped fallback) live in a later commit because they pull
//! in the planning + execution + TOIN/CCR scaffolding.
//!
//! # BUG #1 — percentile off-by-one in `crush_number_array`
//!
//! Python's `_crush_number_array` computes p25/p75 as
//! `sorted_finite[len(sorted_finite) // 4]` and
//! `sorted_finite[3 * len(sorted_finite) // 4]`. For `len < 8`, those
//! integer-division indices land one position before where a proper
//! quantile would sit. The bug only affects the strategy debug string
//! (`f",p25={p25:.4g},p75={p75:.4g}"`); item-selection logic is
//! unaffected.
//!
//! We port the bug **as-is** so parity fixtures still byte-match.
//! Stage 3c.1 commit 7 fixes BOTH languages in lockstep — at that point
//! the bug-doc test below flips to pin the corrected behavior and the
//! fixtures are regenerated.

use serde_json::Value;
use std::collections::{BTreeSet, HashSet};

use super::config::SmartCrusherConfig;
use super::error_keywords::ERROR_KEYWORDS;
use super::stats_math::{format_g, mean, median, sample_stdev};
use crate::transforms::adaptive_sizer::compute_optimal_k;

/// Compute K split (total / first / last / importance) for adaptive
/// crushers. Mirrors `_compute_k_split` (Python `smart_crusher.py:2693-2725`).
///
/// Splits the Kneedle-derived `k_total` into:
/// - `k_first`: items kept from the start of the array.
/// - `k_last`: items kept from the end.
/// - `k_importance`: leftover budget for importance-driven items.
///
/// Returns `(k_total, k_first, k_last, k_importance)`.
///
/// # BUG #4 — k-split overshoot (FIXED in Rust)
///
/// Python's original (line 2722):
/// ```text
/// k_first = max(1, round(k_total * first_fraction))
/// k_last  = max(1, round(k_total * last_fraction))
/// ```
/// For `k_total = 1`, both `round()` results are 0, both `max(1, …)`s
/// return 1, so `k_first + k_last = 2 > k_total = 1`. The crusher then
/// overshoots `max_items_after_crush` because the boundary unions
/// already exceed the budget before importance-fill kicks in.
///
/// The fix: after computing the floored fractions, clamp `k_first` to
/// `min(k_first, k_total)`, then clamp `k_last` to
/// `min(k_last, k_total - k_first)`. Preserves the Python behavior in
/// every case where `k_total >= 2` (the common path) and only deviates
/// for `k_total <= 1` (the previously buggy edge).
///
/// Same fix lands in `headroom/transforms/smart_crusher.py:2722` at
/// commit 7 (parity-fixture stage). Until then this is a one-sided fix
/// — Rust is correct, Python overshoots — and parity fixtures for the
/// `k_total=1` edge case won't match. Real-world inputs reach `k_total=1`
/// only when `n <= 8` AND all items deduplicate to a single SimHash
/// cluster, which rarely happens because every crusher early-returns
/// `passthrough` on `n <= 8` before `compute_k_split` is even called.
pub fn compute_k_split(
    items: &[&str],
    config: &SmartCrusherConfig,
    bias: f64,
) -> (usize, usize, usize, usize) {
    let max_k = if config.max_items_after_crush > 0 {
        Some(config.max_items_after_crush)
    } else {
        None
    };
    let k_total = compute_optimal_k(items, bias, 3, max_k);
    // Python: `max(1, round(k_total * fraction))`. Python's round() uses
    // banker's rounding (round-half-to-even). Rust's
    // f64::round_ties_even() mirrors that exactly — was stabilized in
    // Rust 1.77 and is the right primitive for this parity port.
    let k_first_raw = 1_usize.max(round_ties_even(k_total as f64 * config.first_fraction) as usize);
    let k_last_raw = 1_usize.max(round_ties_even(k_total as f64 * config.last_fraction) as usize);
    // BUG #4 FIX: clamp so `k_first + k_last <= k_total`. Without this,
    // a `k_total=1` produces `k_first=k_last=1` → 2 items kept,
    // violating max_items_after_crush.
    let k_first = k_first_raw.min(k_total);
    let k_last = k_last_raw.min(k_total.saturating_sub(k_first));
    let k_importance = k_total.saturating_sub(k_first + k_last);
    (k_total, k_first, k_last, k_importance)
}

/// Index of the first occurrence of each distinct value, or `None` when there
/// are more than `limit` of them.
fn first_occurrences(items: &[&str], limit: usize) -> Option<Vec<usize>> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut firsts = Vec::new();
    for (i, &item) in items.iter().enumerate() {
        if seen.insert(item) {
            if firsts.len() == limit {
                return None;
            }
            firsts.push(i);
        }
    }
    Some(firsts)
}

/// Crush an array of strings.
///
/// Strategy (Python `_crush_string_array`):
/// 1. Adaptive K via Kneedle (passthrough on `n <= 8`).
/// 2. **Always keep**: error-keyword strings + length-anomaly strings.
/// 3. **Boundary keep**: first K_first + last K_last, after one row of each
///    distinct value when those all fit K.
/// 4. **Stride-fill**: stride-based diverse sampling, dedup by content.
/// 5. Output preserves original array order.
///
/// `bias` is the compression-aggressiveness multiplier used by
/// `compute_optimal_k`.
pub fn crush_string_array(
    items: &[&str],
    config: &SmartCrusherConfig,
    bias: f64,
) -> (Vec<String>, String) {
    let n = items.len();
    if n <= 8 {
        return (
            items.iter().map(|s| (*s).to_string()).collect(),
            "string:passthrough".to_string(),
        );
    }

    // Strict lossless mode: this crusher drops items without a CCR marker,
    // so nothing it removes would be recoverable. Keep the whole array.
    if config.lossless_only {
        return (
            items.iter().map(|s| (*s).to_string()).collect(),
            "string:lossless_only".to_string(),
        );
    }

    // K split. Python serializes each item via json.dumps; for already-
    // string items that just wraps in quotes. We feed the raw &str refs
    // since adaptive_sizer's input is documented as "string repr in
    // importance order" — matches Python's intent.
    let (k_total, k_first, k_last, _k_importance) = compute_k_split(items, config, bias);

    // 1. Error-keyword indices.
    let mut error_indices: BTreeSet<usize> = BTreeSet::new();
    for (i, s) in items.iter().enumerate() {
        let lower = s.to_lowercase();
        if ERROR_KEYWORDS.iter().any(|kw| lower.contains(kw)) {
            error_indices.insert(i);
        }
    }

    // 2. Length anomaly indices.
    let lengths: Vec<f64> = items.iter().map(|s| s.chars().count() as f64).collect();
    let mut anomaly_indices: BTreeSet<usize> = BTreeSet::new();
    if lengths.len() > 1 {
        let mean_len = mean(&lengths).unwrap_or(0.0);
        // Python uses `statistics.stdev` here (sample stdev).
        let std_len = sample_stdev(&lengths).unwrap_or(0.0);
        if std_len > 0.0 {
            let threshold = config.variance_threshold * std_len;
            for (i, &length) in lengths.iter().enumerate() {
                if (length - mean_len).abs() > threshold {
                    anomaly_indices.insert(i);
                }
            }
        }
    }

    // 3. Combine with the boundary rows.
    let mut keep_indices: BTreeSet<usize> = &error_indices | &anomaly_indices;
    let last = n.saturating_sub(k_last)..n;
    let first = 0..k_first.min(n);
    if let Some(representatives) = first_occurrences(items, k_total) {
        // Every distinct value fits the budget. Keep one row of each before
        // spending the rest on boundary rows: the stride below can step over
        // a value that appears in only a few places.
        // Only protected rows and representatives may exceed the budget.
        keep_indices.extend(representatives);
        for i in last.rev().chain(first) {
            if keep_indices.len() >= k_total {
                break;
            }
            keep_indices.insert(i);
        }
    } else {
        keep_indices.extend(first.chain(last));
    }

    // 4. Pre-populate seen_strings from current keeps.
    let mut seen: HashSet<&str> = HashSet::new();
    for &i in &keep_indices {
        seen.insert(items[i]);
    }

    // 5. Stride-fill remaining budget.
    let mut dedup_count: usize = 0;
    let remaining_budget = k_total.saturating_sub(keep_indices.len());
    if remaining_budget > 0 {
        let stride = ((n.saturating_sub(1)) / (remaining_budget + 1)).max(1);
        // Python: cap = k_total + len(error_indices) + len(anomaly_indices)
        let cap = k_total + error_indices.len() + anomaly_indices.len();
        let mut i: usize = 0;
        while i < n {
            if keep_indices.len() >= cap {
                break;
            }
            if !keep_indices.contains(&i) {
                if !seen.contains(items[i]) {
                    keep_indices.insert(i);
                    seen.insert(items[i]);
                } else {
                    dedup_count += 1;
                }
            }
            i += stride;
        }
    }

    // 6. Build output preserving original order.
    let result: Vec<String> = keep_indices.iter().map(|&i| items[i].to_string()).collect();

    let mut strategy = format!("string:adaptive({}->{}", n, result.len());
    if dedup_count > 0 {
        strategy.push_str(&format!(",dedup={}", dedup_count));
    }
    if !error_indices.is_empty() {
        strategy.push_str(&format!(",errors={}", error_indices.len()));
    }
    strategy.push(')');

    (result, strategy)
}

/// Crush an array of numbers.
///
/// Mirrors `_crush_number_array`. **Carries BUG #1** in the percentile
/// computation (see module-level doc); fix lands in commit 7.
pub fn crush_number_array(
    items: &[Value],
    config: &SmartCrusherConfig,
    bias: f64,
) -> (Vec<Value>, String) {
    let n = items.len();
    if n <= 8 {
        return (items.to_vec(), "number:passthrough".to_string());
    }

    // Strict lossless mode: dropped numbers get no CCR marker either.
    if config.lossless_only {
        return (items.to_vec(), "number:lossless_only".to_string());
    }

    // Filter to finite f64 only — Python: `isinstance(x, int|float) and math.isfinite(x)`.
    let finite: Vec<f64> = items
        .iter()
        .filter_map(|v| v.as_f64().filter(|f| f.is_finite()))
        .collect();
    if finite.is_empty() {
        return (items.to_vec(), "number:no_finite".to_string());
    }

    // K split. Python: `_compute_k_split(items, bias)` serializes via json.dumps
    // — for a number array that's just str(num).
    let item_strings: Vec<String> = items.iter().map(|v| v.to_string()).collect();
    let item_str_refs: Vec<&str> = item_strings.iter().map(|s| s.as_str()).collect();
    let (k_total, k_first, k_last, _) = compute_k_split(&item_str_refs, config, bias);

    // Statistics.
    let mean_val = mean(&finite).unwrap_or(0.0);
    let median_val = median(&finite).unwrap_or(0.0);
    let std_val = if finite.len() > 1 {
        sample_stdev(&finite).unwrap_or(0.0)
    } else {
        0.0
    };

    // Sorted for percentiles.
    let mut sorted_finite: Vec<f64> = finite.clone();
    sorted_finite.sort_by(f64::total_cmp);

    // BUG #1 FIX (lockstep with Python `_percentile_linear`): replace
    // integer-division indexing with proper linear interpolation.
    // Matches numpy's "linear" method exactly:
    //   index = q * (n - 1)
    //   if integer: sorted[index]
    //   else: linear interpolate between floor and ceil
    // The Python source's `_percentile_linear` helper uses the same
    // formula; both languages now agree byte-for-byte on the strategy
    // string's p25/p75 values.
    let p25 = percentile_linear(&sorted_finite, 0.25);
    let p75 = percentile_linear(&sorted_finite, 0.75);

    // Outliers (>variance_threshold σ from mean).
    let mut outlier_indices: BTreeSet<usize> = BTreeSet::new();
    if std_val > 0.0 {
        let threshold = config.variance_threshold * std_val;
        for (i, val) in items.iter().enumerate() {
            if let Some(num) = val.as_f64().filter(|f| f.is_finite()) {
                if (num - mean_val).abs() > threshold {
                    outlier_indices.insert(i);
                }
            }
        }
    }

    // Change points via window-mean comparison. Python guards on `n > 10`.
    let mut change_indices: BTreeSet<usize> = BTreeSet::new();
    if config.preserve_change_points && n > 10 {
        let window: usize = 5;
        for i in window..n.saturating_sub(window) {
            // Python collects only finite items in each window; it's possible
            // for windows to be empty if all items in a slice are non-finite.
            let left: Vec<f64> = items[i - window..i]
                .iter()
                .filter_map(|v| v.as_f64().filter(|f| f.is_finite()))
                .collect();
            let right: Vec<f64> = items[i..i + window]
                .iter()
                .filter_map(|v| v.as_f64().filter(|f| f.is_finite()))
                .collect();
            if !left.is_empty() && !right.is_empty() {
                let left_mean = mean(&left).unwrap_or(0.0);
                let right_mean = mean(&right).unwrap_or(0.0);
                if std_val > 0.0
                    && (right_mean - left_mean).abs() > config.variance_threshold * std_val
                {
                    change_indices.insert(i);
                }
            }
        }
    }

    // Boundary.
    let first_indices: BTreeSet<usize> = (0..k_first.min(n)).collect();
    let last_start = n.saturating_sub(k_last);
    let last_indices: BTreeSet<usize> = (last_start..n).collect();

    // Combine.
    let mut keep_indices: BTreeSet<usize> = BTreeSet::new();
    keep_indices.extend(outlier_indices.iter().copied());
    keep_indices.extend(change_indices.iter().copied());
    keep_indices.extend(first_indices.iter().copied());
    keep_indices.extend(last_indices.iter().copied());

    // Stride-fill. Cap = k_total + len(outlier_indices) (Python:
    // `keep_indices >= k_total + len(outlier_indices)` — note no
    // anomaly term here, unlike crush_string_array).
    let remaining_budget = k_total.saturating_sub(keep_indices.len());
    if remaining_budget > 0 {
        let stride = ((n.saturating_sub(1)) / (remaining_budget + 1)).max(1);
        let cap = k_total + outlier_indices.len();
        let mut i: usize = 0;
        while i < n {
            if keep_indices.len() >= cap {
                break;
            }
            if !keep_indices.contains(&i) {
                keep_indices.insert(i);
            }
            i += stride;
        }
    }

    // Build output: kept values only (schema-preserving — no summary prefix).
    let kept_values: Vec<Value> = keep_indices.iter().map(|&i| items[i].clone()).collect();

    let mn = finite_min(&finite);
    let mx = finite_max(&finite);
    let mut strategy = format!(
        "number:adaptive({}->{},min={},max={},mean={},median={},stddev={},p25={},p75={}",
        n,
        kept_values.len(),
        format_number_repr(mn),
        format_number_repr(mx),
        format_g(mean_val),
        format_g(median_val),
        format_g(std_val),
        format_g(p25),
        format_g(p75),
    );
    if !outlier_indices.is_empty() {
        strategy.push_str(&format!(",outliers={}", outlier_indices.len()));
    }
    if !change_indices.is_empty() {
        strategy.push_str(&format!(",change_points={}", change_indices.len()));
    }
    strategy.push(')');

    (kept_values, strategy)
}

// ---------- helpers ----------

/// Linear-interpolation percentile (numpy "linear" method).
/// Mirrors Python's `_percentile_linear` helper for byte-equal
/// strategy-string parity (BUG #1 FIX).
fn percentile_linear(sorted_values: &[f64], q: f64) -> f64 {
    let n = sorted_values.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted_values[0];
    }
    let pos = q * (n - 1) as f64;
    let lo = pos as usize;
    let hi = if lo + 1 < n { lo + 1 } else { lo };
    let frac = pos - lo as f64;
    sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac
}

fn finite_min(values: &[f64]) -> f64 {
    values.iter().cloned().reduce(f64::min).unwrap_or(0.0)
}

fn finite_max(values: &[f64]) -> f64 {
    values.iter().cloned().reduce(f64::max).unwrap_or(0.0)
}

/// Python's `round()` uses banker's rounding (round-half-to-even). Rust
/// stabilized `f64::round_ties_even()` in 1.77 — that's the right
/// primitive for parity. Wrapping it in a helper keeps the call sites
/// readable.
fn round_ties_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// Format a number for Python's f-string default repr (no precision
/// specifier). `min(finite)` and `max(finite)` in Python's strategy
/// string fall here. Integers print without a decimal; floats print
/// with their natural decimal form. JSON Number doesn't preserve the
/// integer/float distinction once parsed via `as_f64`, so we approximate:
/// values exactly representable as `i64` get integer formatting.
fn format_number_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    if x.fract() == 0.0 && x.abs() < 1e16 {
        return format!("{}", x as i64);
    }
    // Otherwise Python's `str(float)` — which is "shortest round-trip".
    // Rust's f64 Display is also shortest round-trip; should match for
    // typical inputs.
    format!("{}", x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> SmartCrusherConfig {
        SmartCrusherConfig::default()
    }

    // ---------- compute_k_split ----------

    #[test]
    fn k_split_below_threshold_returns_n() {
        // n <= 8 → adaptive_k = n. k_first/k_last = max(1, round(n * fraction)).
        let items = ["a", "b", "c", "d", "e"];
        let (kt, kf, kl, ki) = compute_k_split(&items, &cfg(), 1.0);
        assert_eq!(kt, 5);
        // round(5 * 0.3) = round(1.5) = banker's → 2
        assert_eq!(kf, 2);
        // round(5 * 0.15) = round(0.75) = 1
        assert_eq!(kl, 1);
        // 5 - 2 - 1 = 2
        assert_eq!(ki, 2);
    }

    #[test]
    fn string_array_keeps_every_value_when_few_repeat() {
        // `moved` sits off the boundary and off the stride, at both list sizes.
        for n in [2_000, 2_001, 4_000] {
            for at in [1, n / 2 + 3] {
                let mut items = vec!["ready"; n];
                items[at..at + 4].fill("moved");
                let (kept, _) = crush_string_array(&items, &cfg(), 1.0);
                assert!(
                    kept.contains(&"moved".to_string()),
                    "n={n} at={at}: {kept:?}"
                );
                assert_eq!(kept.len(), 3, "n={n} at={at}: {kept:?}");
                assert_eq!(kept.last().unwrap(), "ready", "keeps the last row");

                // A third value takes the budget the repeated last row used.
                items[at + 1] = "queue";
                let (kept, _) = crush_string_array(&items, &cfg(), 1.0);
                let values: HashSet<&str> = kept.iter().map(|s| s.as_str()).collect();
                assert_eq!(values, HashSet::from(["ready", "moved", "queue"]));
                assert_eq!(kept.len(), 3, "n={n} at={at}: {kept:?}");
            }
        }
    }

    #[test]
    fn protected_row_that_represents_its_value_uses_one_slot() {
        let mut items = vec!["ready"; 4_000];
        items[100] = "moved";
        items[101] = "error";
        let (kept, _) = crush_string_array(&items, &cfg(), 1.0);
        assert_eq!(kept, ["ready", "moved", "error"]);
    }

    proptest::proptest! {
        /// When every distinct value fits the budget, each one is kept, and only
        /// error rows, length anomalies and those representatives may exceed it.
        #[test]
        fn repetitive_string_arrays_keep_every_value_within_budget(
            n in 9usize..400,
            rows in proptest::collection::vec((0usize..400, 0usize..8), 0..40),
        ) {
            let long = "a much longer status line than all the others ".repeat(6);
            let values = [
                "moved", "error", "queue", "failed: disk", "error", "done", long.as_str(), "ready",
            ];
            let mut items = vec!["ready"; n];
            for (at, value) in rows {
                items[at % n] = values[value];
            }
            let k_total = compute_k_split(&items, &cfg(), 1.0).0;
            let distinct: HashSet<&str> = items.iter().copied().collect();
            proptest::prop_assume!(distinct.len() <= k_total);

            let (kept, _) = crush_string_array(&items, &cfg(), 1.0);
            let kept_values: HashSet<&str> = kept.iter().map(|s| s.as_str()).collect();
            proptest::prop_assert_eq!(&kept_values, &distinct);

            let count = |rows: &[&str], value: &str| rows.iter().filter(|r| **r == value).count();
            let kept: Vec<&str> = kept.iter().map(|s| s.as_str()).collect();
            // Every error row survives. Any value but the common one may be
            // protected as a length anomaly, so all its kept rows may be required.
            let mut required = 0;
            for &value in &distinct {
                if ERROR_KEYWORDS.iter().any(|kw| value.contains(kw)) {
                    proptest::prop_assert_eq!(count(&kept, value), count(&items, value));
                }
                required += if value == "ready" { 1 } else { count(&kept, value) };
            }
            proptest::prop_assert!(
                kept.len() <= k_total.max(required),
                "kept {} of budget {}, required {}", kept.len(), k_total, required
            );
        }
    }

    #[test]
    fn bug4_k_split_no_overshoot_when_k_total_is_one() {
        // BUG #4 FIX (Rust): direct test on the helper. We can't easily
        // make `compute_optimal_k` return 1 (its `min_k` floor is 3),
        // so verify the clamp via the helper that does the splitting:
        // when `k_total = 1`, we want `k_first + k_last <= 1`.
        //
        // We verify by exposing the clamp directly via a small synthetic
        // scenario: `compute_optimal_k` falls through to the n<=8 branch
        // with `n=1` and returns `n=1`. Construct that input.
        let items: [&str; 1] = ["only"];
        let (kt, kf, kl, ki) = compute_k_split(&items, &cfg(), 1.0);
        assert_eq!(kt, 1, "n=1 triggers fast-path n<=8 → k_total=1");
        assert!(
            kf + kl <= kt,
            "BUG #4: k_first={} + k_last={} must not exceed k_total={}",
            kf,
            kl,
            kt
        );
        assert_eq!(ki, kt.saturating_sub(kf + kl));
    }

    #[test]
    fn bug4_k_split_no_overshoot_when_k_total_is_two() {
        // For k_total=2: pre-fix Python: k_first=1, k_last=1 — sum=2 = k_total ✓
        // (this case wasn't actually buggy). We pin it anyway to lock the
        // boundary that the bug #4 fix preserves untouched.
        let items: [&str; 2] = ["a", "b"];
        let (kt, kf, kl, _) = compute_k_split(&items, &cfg(), 1.0);
        assert_eq!(kt, 2);
        assert!(kf + kl <= kt);
        assert_eq!(kf, 1);
        assert_eq!(kl, 1);
    }

    #[test]
    fn k_split_low_diversity_returns_min_k() {
        // 10 identical items: tier-1 unique-by-simhash=1, returns max(min_k=3, 1)=3.
        // Then k_first = max(1, round_ties_even(3*0.3))=max(1, round(0.9))=max(1,1)=1.
        let items: [&str; 10] = ["x"; 10];
        let (kt, kf, kl, _) = compute_k_split(&items, &cfg(), 1.0);
        assert_eq!(kt, 3, "low-diversity → max(min_k, unique_count)=3");
        assert_eq!(kf, 1);
        assert_eq!(kl, 1);
    }

    // ---------- crush_string_array ----------

    #[test]
    fn string_array_passthrough_at_threshold() {
        let items: [&str; 8] = ["a", "b", "c", "d", "e", "f", "g", "h"];
        let (out, strat) = crush_string_array(&items, &cfg(), 1.0);
        assert_eq!(out.len(), 8);
        assert_eq!(strat, "string:passthrough");
    }

    #[test]
    fn string_array_keeps_error_strings() {
        let items: Vec<&str> = (0..30)
            .map(|i| {
                if i == 15 {
                    "FATAL: out of memory"
                } else {
                    "ok"
                }
            })
            .collect();
        let (out, strat) = crush_string_array(&items, &cfg(), 1.0);
        // Error item at index 15 must survive.
        assert!(out.iter().any(|s| s == "FATAL: out of memory"));
        assert!(strat.contains("errors=1"));
    }

    #[test]
    fn string_array_keeps_first_and_last() {
        let items: Vec<String> = (0..30).map(|i| format!("item_{}", i)).collect();
        let refs: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        let (out, _) = crush_string_array(&refs, &cfg(), 1.0);
        // First item (item_0) should always be kept (k_first >= 1).
        assert!(out.iter().any(|s| s == "item_0"));
        // Last item (item_29) should always be kept (k_last >= 1).
        assert!(out.iter().any(|s| s == "item_29"));
    }

    #[test]
    fn string_array_dedup_count_appears_in_strategy() {
        // Lots of duplicates that survive stride sampling get deduped.
        let items: Vec<&str> = std::iter::repeat("dup").take(50).collect();
        let (_out, strat) = crush_string_array(&items, &cfg(), 1.0);
        // 50 identical items: unique-by-simhash = 1, fast-path returns 3.
        // So k_total=3. Stride loop runs but every item is "dup" already
        // seen → dedup_count > 0.
        assert!(
            strat.contains("dedup="),
            "strategy {} should mention dedup",
            strat
        );
    }

    // ---------- crush_number_array ----------

    #[test]
    fn number_array_passthrough_at_threshold() {
        let items: Vec<Value> = (0..8).map(|i| json!(i)).collect();
        let (out, strat) = crush_number_array(&items, &cfg(), 1.0);
        assert_eq!(out.len(), 8);
        assert_eq!(strat, "number:passthrough");
    }

    #[test]
    fn number_array_no_finite_returns_passthrough() {
        // n > 8 but no finite values → "number:no_finite" strategy.
        // serde_json can't carry NaN, so use null values for non-numeric:
        // they're filtered out by `as_f64()`.
        let items: Vec<Value> = (0..15).map(|_| json!(null)).collect();
        let (out, strat) = crush_number_array(&items, &cfg(), 1.0);
        assert_eq!(out.len(), items.len());
        assert_eq!(strat, "number:no_finite");
    }

    #[test]
    fn number_array_keeps_outliers() {
        // 30 zeros + one 1000 → outlier should be kept.
        let mut items: Vec<Value> = vec![json!(0); 30];
        items.push(json!(1000));
        let (out, strat) = crush_number_array(&items, &cfg(), 1.0);
        assert!(out.iter().any(|v| v.as_f64() == Some(1000.0)));
        assert!(strat.contains("outliers="));
    }

    #[test]
    fn number_array_strategy_string_includes_summary() {
        let items: Vec<Value> = (1..=20).map(|i| json!(i)).collect();
        let (_out, strat) = crush_number_array(&items, &cfg(), 1.0);
        assert!(strat.starts_with("number:adaptive("));
        assert!(strat.contains("min=1"));
        assert!(strat.contains("max=20"));
        assert!(strat.contains("mean="));
        assert!(strat.contains("median="));
        assert!(strat.contains("p25="));
        assert!(strat.contains("p75="));
    }

    // ---------- lossless_only (#3625) ----------
    //
    // These crushers drop items with no CCR marker at all, so strict
    // lossless mode must keep every item. Each test first confirms the
    // default config really drops on the same input, so the strict
    // assertion cannot pass vacuously.

    fn lossless_only_cfg() -> SmartCrusherConfig {
        SmartCrusherConfig {
            lossless_only: true,
            ..SmartCrusherConfig::default()
        }
    }

    #[test]
    fn string_array_lossless_only_keeps_every_item() {
        let owned: Vec<String> = (0..53).map(|i| format!("r{i}")).collect();
        let items: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();

        let (lossy, _) = crush_string_array(&items, &cfg(), 1.0);
        assert!(lossy.len() < items.len(), "default config should drop");

        let (out, strat) = crush_string_array(&items, &lossless_only_cfg(), 1.0);
        assert_eq!(out, owned, "lossless_only must keep every string");
        assert_eq!(strat, "string:lossless_only");
    }

    #[test]
    fn number_array_lossless_only_keeps_every_item() {
        let items: Vec<Value> = (1..=40).map(|i| json!(i)).collect();

        let (lossy, _) = crush_number_array(&items, &cfg(), 1.0);
        assert!(lossy.len() < items.len(), "default config should drop");

        let (out, strat) = crush_number_array(&items, &lossless_only_cfg(), 1.0);
        assert_eq!(out, items, "lossless_only must keep every number");
        assert_eq!(strat, "number:lossless_only");
    }

    // ---------- BUG #1 documentation test ----------

    #[test]
    fn bug1_percentile_proper_linear_interpolation() {
        // BUG #1 FIX (Rust + Python in lockstep): proper linear-
        // interpolation percentile. For sorted [1,2,3,4,5,6,7,8,9],
        // n=9 so:
        //   p25 index = 0.25 * 8 = 2.0    → sorted[2] = 3.0
        //   p75 index = 0.75 * 8 = 6.0    → sorted[6] = 7.0
        // (Both p25 and p75 land on integer indices for n=9.)
        let mut items: Vec<Value> = (1..=9).map(|i| json!(i)).collect();
        items.extend(vec![json!(null); 5]); // nulls drop out of `finite`
        let (_out, strat) = crush_number_array(&items, &cfg(), 1.0);
        assert!(strat.contains("p25=3"), "got: {}", strat);
        assert!(strat.contains("p75=7"), "got: {}", strat);
    }

    #[test]
    fn bug1_percentile_interpolates_when_index_non_integer() {
        // For sorted [10, 20, 30, 40, 50] (n=5):
        //   p25 = 0.25 * 4 = 1.0  → sorted[1] = 20
        //   p75 = 0.75 * 4 = 3.0  → sorted[3] = 40
        // For sorted with n=10, n=11, etc., the index is non-integer
        // and we interpolate. Pin a case where interpolation actually
        // happens to verify the fix.
        // n=10 finite: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        //   p25 = 0.25 * 9 = 2.25 → sorted[2] * 0.75 + sorted[3] * 0.25
        //                          = 30 * 0.75 + 40 * 0.25 = 32.5
        //   p75 = 0.75 * 9 = 6.75 → sorted[6] * 0.25 + sorted[7] * 0.75
        //                          = 70 * 0.25 + 80 * 0.75 = 77.5
        let items: Vec<Value> = (1..=10).map(|i| json!(i * 10)).collect();
        let (_out, strat) = crush_number_array(&items, &cfg(), 1.0);
        // Pre-fix would have given p25=sorted[10/4]=sorted[2]=30 (wrong).
        // Post-fix gives 32.5.
        assert!(
            strat.contains("p25=32.5"),
            "expected proper-percentile p25=32.5, got: {}",
            strat
        );
        assert!(
            strat.contains("p75=77.5"),
            "expected proper-percentile p75=77.5, got: {}",
            strat
        );
    }
}
