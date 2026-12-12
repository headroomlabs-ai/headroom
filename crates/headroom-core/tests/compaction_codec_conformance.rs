//! Cross-language conformance for the csv-schema codec.
//!
//! `tests/parity/fixtures/compaction_codec/cases.json` (recorded by
//! `tests/parity/record_compaction_codec.py`) holds `(input, render,
//! expected)` cases from every producer plus hand-written adversarial
//! texts. This test and `tests/test_transforms/test_compaction_codec_conformance.py`
//! decode every render and must both reproduce `expected`, `null` included.

use std::path::PathBuf;

use headroom_core::transforms::smart_crusher::compaction::{decode, decodes_to};
use serde_json::Value;

fn cases() -> Vec<Value> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/fixtures/compaction_codec/cases.json");
    let text = std::fs::read_to_string(&path).expect("read conformance fixtures");
    serde_json::from_str(&text).expect("parse conformance fixtures")
}

fn parse(text: &Value) -> Option<Value> {
    text.as_str()
        .map(|t| serde_json::from_str(t).expect("fixture JSON text"))
}

#[test]
fn every_render_decodes_to_the_recorded_answer() {
    let cases = cases();
    assert!(cases.len() > 100, "only {} cases", cases.len());
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let render = case["render"].as_str().unwrap();
        // `expected` is the compact serialization of the decoded array, so
        // comparing serializations is exact: key order and number tokens
        // included. (Some expected values nest deeper than serde_json will
        // parse back.)
        let got = decode(render).map(|rows| Value::Array(rows).to_string());
        assert_eq!(got.as_deref(), case["expected"].as_str(), "{name}");
    }
}

#[test]
fn a_lossless_label_means_the_input_comes_back() {
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        let Some(Value::Array(input)) = parse(&case["input"]) else {
            continue;
        };
        let render = case["render"].as_str().unwrap();
        if case["lossless"] == Value::Bool(true) {
            assert!(decodes_to(render, &input), "{name}");
        }
        // Renders the old code labelled lossless decode to the same
        // values or to nothing. (Old column order did not follow the
        // input's key order, so compare objects as maps here.)
        if name.starts_with("legacy/") {
            if let Some(decoded) = decode(render) {
                assert_eq!(decoded, input, "{name}");
            }
        }
    }
}
