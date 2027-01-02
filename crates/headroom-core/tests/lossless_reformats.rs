//! Lossless reformats on real tool output, plus round-trip properties.
//!
//! Fixtures in `tests/fixtures/lossless_reformats/` are captured tool
//! outputs (`input`) with the bytes Python's `lossless_compaction` folds
//! produce for them (`python`). The Rust ports must emit the same bytes,
//! and every fold they return must decode back to the input exactly.

use std::path::PathBuf;

use headroom_core::transforms::pipeline::reformats::{
    line_runs::{collapse_runs, expand_runs},
    path_heading::{path_heading, path_unheading},
    search_heading::{search_dir_heading, search_dir_unheading, search_heading, search_unheading},
    LineRuns, PathHeading, SearchHeading, TerminalCleanup,
};
use proptest::prelude::*;
use serde_json::Value;

fn fixtures() -> Vec<(String, Value)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lossless_reformats");
    let mut out: Vec<(String, Value)> = std::fs::read_dir(&dir)
        .expect("fixture dir")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| {
            let v =
                serde_json::from_str(&std::fs::read_to_string(&p).expect("read")).expect("json");
            (p.file_name().unwrap().to_string_lossy().into_owned(), v)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(!out.is_empty(), "no fixtures in {dir:?}");
    out
}

#[test]
fn rust_folds_match_python_byte_for_byte() {
    for (name, f) in fixtures() {
        let input = f["input"].as_str().unwrap();
        let py = &f["python"];
        assert_eq!(
            collapse_runs(input),
            py["collapse_runs"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            search_heading(input),
            py["search_heading"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            search_dir_heading(input, false),
            py["search_dir_heading"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            path_heading(input, false),
            py["path_heading"].as_str().unwrap(),
            "{name}"
        );
        // Recorded for a listing whose rows fold only when it is known to be one.
        if let Some(listing) = py.get("path_heading_listing") {
            assert_eq!(
                path_heading(input, true),
                listing.as_str().unwrap(),
                "{name}"
            );
        }
    }
}

#[test]
fn every_returned_fold_round_trips_and_shrinks() {
    let mut folded = 0;
    for (name, f) in fixtures() {
        let input = f["input"].as_str().unwrap();
        if let Some(out) = LineRuns.collapse(input) {
            assert_eq!(
                expand_runs(&out, input.len()).as_deref(),
                Some(input),
                "{name}"
            );
            assert!(out.len() < input.len());
            folded += 1;
        }
        if let Some(out) = SearchHeading.fold(input) {
            assert!(
                search_unheading(&out) == input
                    || search_dir_unheading(&out, false) == input
                    || search_dir_unheading(&out, true) == input,
                "{name}"
            );
            assert!(out.len() < input.len());
            folded += 1;
        }
        if let Some(out) = PathHeading.fold(input) {
            assert_eq!(path_unheading(&out), input, "{name}");
            assert!(out.len() < input.len());
            folded += 1;
        }
    }
    assert!(
        folded >= 6,
        "fixtures should exercise every fold, got {folded}"
    );
}

#[test]
fn colour_is_stripped_and_every_line_kept() {
    let (_, f) = fixtures()
        .into_iter()
        .find(|(n, _)| n == "072_cargo_build_errors_color.json")
        .unwrap();
    let input = f["input"].as_str().unwrap();
    let out = TerminalCleanup.normalize(input).unwrap();
    assert!(!out.contains('\x1b'));
    assert_eq!(out.matches('\n').count(), input.matches('\n').count());
    assert_eq!(TerminalCleanup.normalize(&out), None, "not idempotent");
}

#[test]
fn carriage_return_redraws_are_left_unchanged() {
    // A bare `\r` (and erase-in-line) is never emulated: the same bytes
    // also separate records, so the whole input passes through.
    for name in ["155_progress_cr.json", "093_pip_install_venv_tty.json"] {
        let (_, f) = fixtures().into_iter().find(|(n, _)| n == name).unwrap();
        let input = f["input"].as_str().unwrap();
        assert_eq!(TerminalCleanup.normalize(input), None, "{name}");
    }
}

fn line() -> impl Strategy<Value = String> {
    prop_oneof![
        Just(String::new()),
        Just("src/a.rs:3:use std::fs;".to_string()),
        Just("src/a.rs:9:fn main() {}".to_string()),
        Just("src/b/c.rs:12:x".to_string()),
        Just("12:00 lunch".to_string()),
        Just("src/".to_string()),
        Just("./src/x/y.py".to_string()),
        Just("./setup.py".to_string()),
        Just("... (repeated 3 times)".to_string()),
        Just("2026-09-02 14:30:00 a:1:b".to_string()),
        "[a-z:/. 0-9]{0,12}",
    ]
}

proptest! {
    #[test]
    fn folds_never_return_text_that_decodes_differently(lines in prop::collection::vec(line(), 0..24), trailing in any::<bool>()) {
        let mut text = lines.join("\n");
        if trailing { text.push('\n'); }
        if let Some(out) = LineRuns.collapse(&text) {
            prop_assert_eq!(expand_runs(&out, text.len()), Some(text.clone()));
        }
        if let Some(out) = SearchHeading.fold(&text) {
            prop_assert!(search_unheading(&out) == text || search_dir_unheading(&out, false) == text);
        }
        for out in [PathHeading.fold(&text), PathHeading.fold_listing(&text)].into_iter().flatten() {
            prop_assert_eq!(path_unheading(&out), text.as_str());
        }
    }

    #[test]
    fn terminal_normalisation_is_idempotent_and_escape_free(s in "[a-c\r\n\t\x1b\\[0-9;mK?l]{0,40}") {
        if let Some(out) = TerminalCleanup.normalize(&s) {
            prop_assert!(!out.contains('\x1b'));
            prop_assert_eq!(out.matches('\n').count(), s.matches('\n').count());
            prop_assert_eq!(TerminalCleanup.normalize(&out), None);
        }
    }
}
