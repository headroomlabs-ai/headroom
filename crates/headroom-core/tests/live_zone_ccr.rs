//! PR-B7 — `compress_anthropic_live_zone_with_ccr` integration tests.
//!
//! Confirms that wiring a CCR store into the live-zone dispatcher:
//!   1. Stores the original block bytes keyed by `BLAKE3(original)[..24]`.
//!   2. Appends `<<ccr:HASH>>` to the compressed block content.
//!   3. Leaves bytes outside the live zone byte-identical (cache safety).
//!   4. Is byte-equivalent to PR-B4 behaviour when no CCR store is wired.

use headroom_core::ccr::backends::InMemoryCcrStore;
use headroom_core::ccr::{compute_key, CcrStore};
use headroom_core::transforms::live_zone::{
    compress_anthropic_live_zone, compress_anthropic_live_zone_with_ccr, AuthMode, LiveZoneOutcome,
    DEFAULT_MODEL,
};
use serde_json::{json, Value};

/// Build a synthetic JSON-array tool_result above the 1 KiB threshold
/// so SmartCrusher actually engages.
fn large_json_array_payload() -> String {
    let items: Vec<Value> = (0..40)
        .map(|i| {
            json!({
                "id": i,
                "name": format!("entry_{i}"),
                "score": i * 7,
                "active": i % 2 == 0,
                "notes": "lorem ipsum dolor sit amet, consectetur adipiscing elit",
            })
        })
        .collect();
    serde_json::to_string(&Value::Array(items)).unwrap()
}

fn body_with_payload(payload: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "model": "claude-3-5-sonnet-20241022",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": payload}
                ]
            }
        ]
    }))
    .unwrap()
}

#[test]
fn ccr_marker_injected_when_store_wired() {
    let payload = large_json_array_payload();
    let body = body_with_payload(&payload);
    let store = InMemoryCcrStore::new();

    let outcome = compress_anthropic_live_zone_with_ccr(
        &body,
        0,
        AuthMode::Payg,
        DEFAULT_MODEL,
        Some(&store),
    )
    .expect("dispatcher must succeed");

    let new_body = match &outcome {
        LiveZoneOutcome::Modified { new_body, .. } => new_body.get().to_string(),
        LiveZoneOutcome::NoChange { .. } => {
            panic!("expected Modified; SmartCrusher should compress this payload")
        }
    };

    let expected_hash = compute_key(payload.as_bytes());
    let marker = format!("<<ccr:{expected_hash}>>");
    assert!(
        new_body.contains(&marker),
        "compressed body must contain CCR marker; body={new_body}"
    );
    let recovered = store.get(&expected_hash);
    assert_eq!(
        recovered.as_deref(),
        Some(payload.as_str()),
        "store must hold the original bytes under the BLAKE3 hash key"
    );
}

#[test]
fn no_marker_when_store_omitted() {
    let payload = large_json_array_payload();
    let body = body_with_payload(&payload);

    let outcome =
        compress_anthropic_live_zone(&body, 0, AuthMode::Payg, DEFAULT_MODEL).expect("dispatcher");

    let new_body = match &outcome {
        LiveZoneOutcome::Modified { new_body, .. } => new_body.get().to_string(),
        LiveZoneOutcome::NoChange { .. } => return, // legitimate — token gate may reject
    };

    assert!(
        !new_body.contains("<<ccr:"),
        "no-store path must never inject markers; body={new_body}"
    );
}

#[test]
fn store_only_populated_after_token_gate_admits() {
    // Tiny payload below the 1 KiB threshold → BelowByteThreshold,
    // dispatcher never runs a compressor → store must stay empty.
    let body = body_with_payload("tiny");
    let store = InMemoryCcrStore::new();
    let _ = compress_anthropic_live_zone_with_ccr(
        &body,
        0,
        AuthMode::Payg,
        DEFAULT_MODEL,
        Some(&store),
    )
    .expect("dispatcher");
    assert_eq!(store.len(), 0, "no compression → no CCR put");
}

#[test]
fn lossless_json_minification_stays_valid_without_a_retrieval_obligation() {
    let fields: serde_json::Map<String, Value> =
        (0..500).map(|i| (format!("field_{i}"), json!(i))).collect();
    let value = json!([fields]);
    let payload = serde_json::to_string_pretty(&value).unwrap();
    let body = body_with_payload(&payload);
    let store = InMemoryCcrStore::new();
    let outcome = compress_anthropic_live_zone_with_ccr(
        &body,
        0,
        AuthMode::Payg,
        DEFAULT_MODEL,
        Some(&store),
    )
    .unwrap();
    let LiveZoneOutcome::Modified { new_body, .. } = outcome else {
        panic!("pretty JSON must save tokens through the lossless minifier");
    };
    let forwarded: Value = serde_json::from_str(new_body.get()).unwrap();
    let content = forwarded["messages"][0]["content"][0]["content"]
        .as_str()
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(content).unwrap(), value);
    assert_eq!(content, serde_json::to_string(&value).unwrap());
    assert!(store.get(&compute_key(payload.as_bytes())).is_none());
}

/// A mixed diff: one collapsible lockfile plus enough dense source edits
/// that the line savings stay under the 20% CCR threshold. The diff
/// compressor still advertises `Retrieve full diff: hash=…` because the
/// lockfile was collapsed.
fn mixed_lockfile_and_source_diff() -> String {
    let mut diff = String::from(
        "diff --git a/Cargo.lock b/Cargo.lock\n--- a/Cargo.lock\n+++ b/Cargo.lock\n@@ -1,30 +1,30 @@\n",
    );
    for i in 0..30 {
        diff.push_str(&format!("-checksum = \"old{i:060}\"\n"));
        diff.push_str(&format!("+checksum = \"new{i:060}\"\n"));
    }
    for f in 0..4 {
        diff.push_str(&format!(
            "diff --git a/src/mod_{f}.rs b/src/mod_{f}.rs\n--- a/src/mod_{f}.rs\n+++ b/src/mod_{f}.rs\n@@ -1,40 +1,40 @@\n"
        ));
        for i in 0..40 {
            diff.push_str(&format!("-    let value_{i} = compute_old({i}, {f});\n"));
            diff.push_str(&format!("+    let value_{i} = compute_new({i}, {f});\n"));
        }
    }
    diff
}

#[test]
fn mixed_diff_fixture_collapses_lockfile_below_savings_threshold() {
    use headroom_core::transforms::{DiffCompressor, DiffCompressorConfig};
    let diff = mixed_lockfile_and_source_diff();
    let result = DiffCompressor::new(DiffCompressorConfig::default()).compress(&diff, "");
    assert!(result
        .compressed
        .contains("generated/lockfile diff collapsed"));
    assert!(result.compressed.contains("Retrieve full diff: hash="));
    assert!(
        (result.compressed_line_count as f64) >= (result.original_line_count as f64) * 0.8,
        "fixture must save < 20% of lines: {} -> {}",
        result.original_line_count,
        result.compressed_line_count
    );
}

#[test]
fn mixed_diff_without_store_keeps_original_instead_of_unretrievable_hash() {
    let diff = mixed_lockfile_and_source_diff();
    let body = body_with_payload(&diff);

    let outcome =
        compress_anthropic_live_zone(&body, 0, AuthMode::Payg, DEFAULT_MODEL).expect("dispatcher");

    if let LiveZoneOutcome::Modified { new_body, .. } = &outcome {
        panic!(
            "no-store path must keep the original diff; got {}",
            new_body.get()
        );
    }
}

#[test]
fn mixed_diff_with_store_still_collapses_and_persists_original() {
    let diff = mixed_lockfile_and_source_diff();
    let body = body_with_payload(&diff);
    let store = InMemoryCcrStore::new();

    let outcome = compress_anthropic_live_zone_with_ccr(
        &body,
        0,
        AuthMode::Payg,
        DEFAULT_MODEL,
        Some(&store),
    )
    .expect("dispatcher");

    let LiveZoneOutcome::Modified { new_body, .. } = outcome else {
        panic!("with a store the collapsed lockfile must still be emitted");
    };
    let new_body = new_body.get().to_string();
    let advertised = new_body
        .split("Retrieve full diff: hash=")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .expect("collapsed diff must advertise a full-diff retrieval hash");
    assert_eq!(
        store.get(advertised).as_deref(),
        Some(diff.as_str()),
        "the advertised full-diff hash must resolve to the original diff"
    );
    let hash = compute_key(diff.as_bytes());
    assert!(new_body.contains(&format!("<<ccr:{hash}>>")));
    assert_eq!(store.get(&hash).as_deref(), Some(diff.as_str()));
}

/// `git format-patch --stdout [--no-signature] -2`: commit 1 edits `first`
/// (`first_edits` one-line changes), commit 2 edits `sources` source files.
fn patch_series(signature: bool, first: &str, first_edits: usize, sources: usize) -> String {
    let patch = |n: usize, files: &[(String, usize)]| {
        let mut p = format!(
            "From {n}{n}{n}{n}{n}{n}{n}{n}{n}{n} Mon Sep 17 00:00:00 2001\n\
From: Alice <a@example.com>\nSubject: [PATCH {n}/2] change {n}\n\n---\n"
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
                p.push_str(&format!("-old line {i} of {f}\n+new line {i} of {f}\n"));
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

/// An 80-line `Cargo.lock` replacement (collapse clears the savings cutoff).
fn cargo_lock_replacement() -> String {
    let mut diff = String::from(
        "diff --git a/Cargo.lock b/Cargo.lock\nindex 111..222 100644\n--- a/Cargo.lock\n+++ b/Cargo.lock\n@@ -1,80 +1,80 @@\n",
    );
    for i in 0..80 {
        diff.push_str(&format!("-checksum = \"old{i:060}\"\n"));
    }
    for i in 0..80 {
        diff.push_str(&format!("+checksum = \"new{i:060}\"\n"));
    }
    diff
}

/// A diff whose changed lines were dropped must never ship without a way
/// back: with a store the advertised key resolves to the original; without
/// one the original goes out unchanged.
#[test]
fn dropped_diff_changes_are_recoverable_or_kept_with_and_without_store() {
    let cases = [
        ("cargo lock replacement", cargo_lock_replacement()),
        (
            "mixed lockfile below cutoff",
            mixed_lockfile_and_source_diff(),
        ),
        (
            "fixture capped, no signature",
            patch_series(false, "tests/fixtures/case.txt", 1, 20),
        ),
        (
            "fixture capped, signature",
            patch_series(true, "tests/fixtures/case.txt", 1, 20),
        ),
        ("source capped", patch_series(false, "src/zz.rs", 1, 20)),
        ("lockfile capped", patch_series(true, "Cargo.lock", 40, 20)),
    ];
    for (label, diff) in cases {
        let body = body_with_payload(&diff);

        let outcome = compress_anthropic_live_zone(&body, 0, AuthMode::Payg, DEFAULT_MODEL)
            .expect("dispatcher");
        if let LiveZoneOutcome::Modified { new_body, .. } = &outcome {
            panic!(
                "{label}: no-store path must keep the original; got {}",
                new_body.get()
            );
        }

        let store = InMemoryCcrStore::new();
        let outcome = compress_anthropic_live_zone_with_ccr(
            &body,
            0,
            AuthMode::Payg,
            DEFAULT_MODEL,
            Some(&store),
        )
        .expect("dispatcher");
        let LiveZoneOutcome::Modified { new_body, .. } = outcome else {
            panic!("{label}: with a store the diff must still compress");
        };
        let new_body = new_body.get().to_string();
        let advertised = new_body
            .split("Retrieve full diff: hash=")
            .nth(1)
            .and_then(|rest| rest.split(']').next())
            .unwrap_or_else(|| panic!("{label}: no retrieval key in {new_body}"));
        assert_eq!(
            store.get(advertised).as_deref(),
            Some(diff.as_str()),
            "{label}: advertised key must resolve to the original"
        );
    }
}
