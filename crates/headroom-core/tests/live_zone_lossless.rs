//! The live zone runs lossless reformats before any lossy compressor.
//!
//! One test function on purpose: it flips `HEADROOM_LOSSLESS_COMPACTION`,
//! which every dispatch in this binary reads, so nothing else may run
//! alongside it.

mod common;

use common::body_with_tool_result;
use headroom_core::ccr::backends::InMemoryCcrStore;
use headroom_core::ccr::CcrStore;
use headroom_core::transforms::live_zone::{
    compress_anthropic_live_zone_with_ccr, AuthMode, BlockAction, LiveZoneOutcome, DEFAULT_MODEL,
};
use headroom_core::transforms::pipeline::reformats::{lossless_pass, LOSSLESS_STRATEGIES};
use headroom_core::transforms::{detect_content_type, ContentType};
use serde_json::Value;

/// A coloured install log whose progress lines redraw with `\r` and whose
/// warnings repeat: every byte the lossless pass removes is invisible or
/// repeated.
fn install_log() -> String {
    let mut s = String::new();
    for i in 0..120 {
        s.push_str(&format!("\x1b[32mCollecting\x1b[0m package-{i}\n"));
        for pct in [10, 40, 70] {
            s.push_str(&format!("  {pct}% downloading package-{i}.whl\r"));
        }
        // The last frame keeps the shape of the ones it overwrites; a CR
        // over differently worded text is not treated as a redraw.
        s.push_str(&format!("  100% downloading package-{i}.whl\n"));
    }
    for _ in 0..40 {
        s.push_str("\x1b[33mWARNING: retrying connection to the package index\x1b[0m\n");
    }
    s
}

fn run(text: &str, store: &InMemoryCcrStore) -> (Option<String>, BlockAction) {
    let (body, _) = body_with_tool_result(text);
    let outcome =
        compress_anthropic_live_zone_with_ccr(&body, 0, AuthMode::Payg, DEFAULT_MODEL, Some(store))
            .expect("dispatcher");
    let (content, manifest) = match outcome {
        LiveZoneOutcome::Modified { new_body, manifest } => {
            let v: Value = serde_json::from_str(new_body.get()).unwrap();
            let content = v["messages"][0]["content"][0]["content"]
                .as_str()
                .unwrap()
                .to_string();
            (Some(content), manifest)
        }
        LiveZoneOutcome::NoChange { manifest } => (None, manifest),
    };
    (content, common::tool_result_action(&manifest))
}

#[test]
fn lossless_reformats_ship_without_a_marker_and_honour_the_kill_switch() {
    let text = install_log();
    let content_type = detect_content_type(&text).content_type;
    assert_ne!(content_type, ContentType::SourceCode);
    let expected = lossless_pass(&text, content_type)
        .best
        .expect("lossless pass applies");

    // 1. Lossless output, no retrieval marker, nothing stored.
    let store = InMemoryCcrStore::new();
    let (content, action) = run(&text, &store);
    let BlockAction::Compressed { strategy, .. } = action else {
        panic!("expected Compressed, got {action:?}");
    };
    assert!(LOSSLESS_STRATEGIES.contains(&strategy), "{strategy}");
    let content = content.expect("body modified");
    assert_eq!(
        content, expected.0,
        "live zone ships the lossless pass verbatim"
    );
    assert!(!content.contains("<<ccr:"));
    assert!(!content.contains('\x1b'));
    assert!(content.contains("100% downloading package-119.whl\n"));
    assert!(content.contains("... (repeated 40 times)"));
    assert_eq!(store.len(), 0);

    // 2. Deterministic: the same input gives the same bytes.
    assert_eq!(
        run(&text, &InMemoryCcrStore::new()).0.as_deref(),
        Some(content.as_str())
    );

    // 3. Lossless steps have no minimum size: a short coloured test run,
    //    far below the 5 KiB PlainText threshold that keeps lossy
    //    compressors away, still loses its escapes and nothing else.
    let small = "\x1b[32m.\x1b[0m\x1b[32m.\x1b[0m\x1b[31mF\x1b[0m\n\x1b[1m\x1b[31mFAILED\x1b[0m tests/test_a.py::test_x - assert 1 == 2\n\x1b[31m1 failed\x1b[0m, \x1b[32m2 passed\x1b[0m in 0.01s\n";
    let small_store = InMemoryCcrStore::new();
    let (small_out, action) = run(small, &small_store);
    assert!(
        matches!(
            action,
            BlockAction::Compressed {
                strategy: "terminal_text",
                ..
            }
        ),
        "{action:?}"
    );
    assert_eq!(
        small_out.as_deref(),
        Some("..F\nFAILED tests/test_a.py::test_x - assert 1 == 2\n1 failed, 2 passed in 0.01s\n")
    );
    assert_eq!(small_store.len(), 0);

    // 4. NUL-separated names (`git ls-files -z`) are data, not terminal
    //    decoration: they reach the provider unchanged.
    let nul_list = "README.md\0Cargo.toml\0Cargo.lock\0AGENTS.md\0";
    assert_eq!(run(nul_list, &InMemoryCcrStore::new()).0, None);

    //    Records separated by bare CRs (a file read as is) are data, not a
    //    progress redraw: all three reach the provider.
    let cr_records = "alpha record\rbeta record!\rfinal record!\n";
    let (cr_out, _) = run(cr_records, &InMemoryCcrStore::new());
    let cr_out = cr_out.unwrap_or_else(|| cr_records.to_string());
    for record in ["alpha record", "beta record!", "final record!"] {
        assert!(cr_out.contains(record), "{record} lost: {cr_out:?}");
    }

    // 5. Grep: when the search compressor's rewrite grows the text (an
    //    omission summary over few rows), the exact heading fold ships
    //    instead of the full output.
    let path = format!("src/{}/handler.rs", "deeply_nested_module_name/".repeat(3));
    let grep: String = (1..=6).map(|n| format!("{path}:{n}:x\n")).collect();
    assert_eq!(
        detect_content_type(&grep).content_type,
        ContentType::SearchResults
    );
    let (grep_out, action) = run(&grep, &InMemoryCcrStore::new());
    assert!(
        matches!(
            action,
            BlockAction::Compressed {
                strategy: "search_heading",
                ..
            }
        ),
        "{action:?}"
    );
    let heading: String = std::iter::once(format!("{path}\n"))
        .chain((1..=6).map(|n| format!("{n}:x\n")))
        .collect();
    assert_eq!(grep_out.as_deref(), Some(heading.as_str()));

    // 6. A short JSON array above the byte threshold, below SmartCrusher's
    //    row minimum, still gets the verified csv-schema table.
    let key = "p".repeat(60);
    let rows: Vec<String> = (0..3)
        .map(|i| format!("{{\"{key}\":\"{}\"}}", format!("value {i} ").repeat(13)))
        .collect();
    let array = format!("[{}]", rows.join(","));
    assert!(array.len() > 512);
    let (table, action) = run(&array, &InMemoryCcrStore::new());
    assert!(
        matches!(
            action,
            BlockAction::Compressed {
                strategy: "csv_schema",
                ..
            }
        ),
        "{action:?}"
    );
    assert_eq!(table.unwrap().matches(key.as_str()).count(), 1);

    //    The same array with a key repeated in each row: the parsed rows
    //    keep only the last value, so no table may ship; every value
    //    reaches the provider.
    let dup_rows: Vec<String> = (0..3)
        .map(|i| {
            format!(
                "{{\"{key}\":\"old {i}\",\"{key}\":\"{}\"}}",
                format!("value {i} ").repeat(13)
            )
        })
        .collect();
    let dup_array = format!("[{}]", dup_rows.join(","));
    assert!(dup_array.len() > 512);
    let (dup_out, action) = run(&dup_array, &InMemoryCcrStore::new());
    assert!(
        !matches!(
            action,
            BlockAction::Compressed {
                strategy: "csv_schema" | "smart_crusher",
                ..
            }
        ),
        "{action:?}"
    );
    let dup_out = dup_out.unwrap_or(dup_array);
    assert!((0..3).all(|i| dup_out.contains(&format!("old {i}"))));
    //    Below the threshold too.
    let small_dup = r#"[{"k":"old 0","k":"new 0"},{"k":"old 1","k":"new 1"}]"#;
    let (small_dup_out, _) = run(small_dup, &InMemoryCcrStore::new());
    let small_dup_out = small_dup_out.unwrap_or_else(|| small_dup.to_string());
    assert!(small_dup_out.contains("old 0") && small_dup_out.contains("old 1"));

    // 7. The kill switch turns every lossless reformat off.
    std::env::set_var("HEADROOM_LOSSLESS_COMPACTION", "0");
    let (off_content, action) = run(&text, &InMemoryCcrStore::new());
    std::env::remove_var("HEADROOM_LOSSLESS_COMPACTION");
    assert_ne!(off_content.as_deref(), Some(content.as_str()));
    std::env::set_var("HEADROOM_LOSSLESS_COMPACTION", "0");
    let (small_off, small_action) = run(small, &InMemoryCcrStore::new());
    std::env::remove_var("HEADROOM_LOSSLESS_COMPACTION");
    assert_eq!(small_off, None);
    assert!(matches!(
        small_action,
        BlockAction::BelowByteThreshold { .. }
    ));
    match action {
        BlockAction::Compressed { strategy, .. } => {
            assert!(!LOSSLESS_STRATEGIES.contains(&strategy), "{strategy}")
        }
        BlockAction::NoCompressionApplied { .. } | BlockAction::RejectedNotSmaller { .. } => {}
        other => panic!("unexpected action with the kill switch on: {other:?}"),
    }
}
