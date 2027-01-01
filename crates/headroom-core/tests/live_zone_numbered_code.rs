//! Line-numbered views of source code never reach Kompress (#5113).
//!
//! `Read`, `cat -n` and `nl -ba` number every line, which hides the code
//! from the content detector. The live zone used to route such views as
//! plain text, so Kompress could drop keywords from them.
//!
//! The Kompress slot is process-global and latches on first use, so "was
//! Kompress consulted" is read from whether its construction ever started.
//! That works without a cached model, but only while nothing in this binary
//! dispatches plain text. Keep such tests out of this file.

mod common;

use std::time::{Duration, Instant};

use common::{body_of, body_with_tool_result, dispatch, python_script_source};
use headroom_core::transforms::live_zone::{self, DEFAULT_MODEL};
use headroom_core::transforms::{
    compress_openai_chat_live_zone, compress_openai_responses_live_zone, detect_content_type,
    detect_routing_content_type, AuthMode, BlockAction, ContentType, LiveZoneOutcome,
};
use serde_json::{json, Value};

/// The byte threshold below which plain text is never sent to Kompress.
const PLAIN_TEXT_THRESHOLD: usize = 5120;

fn numbered(source: &str, separator: &str) -> String {
    source
        .lines()
        .enumerate()
        .map(|(i, line)| format!("{:>6}{separator}{line}\n", i + 1))
        .collect()
}

fn go_source() -> String {
    let functions: String = (0..40)
        .map(|i| {
            format!(
                "// Step{i} waits for the queue and records the result.\n\
                 func Step{i}(queue []int) int {{\n\ttotal := {i}\n\
                 \tfor _, item := range queue {{\n\t\ttotal += item\n\t}}\n\
                 \treturn total\n}}\n\n"
            )
        })
        .collect();
    format!("package steps\n\nimport \"fmt\"\n\n{functions}")
}

fn typescript_source() -> String {
    let functions: String = (0..40)
        .map(|i| {
            format!(
                "export function step{i}(queue: number[]): number {{\n\
                 \x20 let total = {i};\n  for (const item of queue) {{\n\
                 \x20   total += item;\n  }}\n  return total;\n}}\n\n"
            )
        })
        .collect();
    format!("import {{ readFile }} from \"node:fs/promises\";\n\n{functions}")
}

fn rust_source() -> String {
    let functions: String = (0..40)
        .map(|i| {
            format!(
                "pub fn step_{i}(queue: &[u64]) -> u64 {{\n    let mut total = {i};\n\
                 \x20   for item in queue {{\n        total += item;\n    }}\n    total\n}}\n\n"
            )
        })
        .collect();
    format!("use std::collections::HashMap;\n\n{functions}")
}

/// Single-file `grep -n -C1` output: every group is an isolated match with
/// one numbered context row on each side, separated from the next group by a
/// standalone `--`.
fn grep_context_view() -> String {
    use std::fmt::Write as _;

    let mut view = String::new();
    for i in 0..60 {
        if i > 0 {
            view.push_str("--\n");
        }
        let match_line = 10 + i * 20;
        let _ = writeln!(view, "{}-def handle_{i}(request):", match_line - 1);
        let _ = writeln!(
            view,
            "{}:    if request.args.get(\"id\") is None:",
            match_line
        );
        let _ = writeln!(view, "{}-        return None", match_line + 1);
    }
    view
}

/// The one compressible block must be routed as code and left alone.
fn assert_forwarded_as_code(outcome: LiveZoneOutcome, label: &str) {
    let LiveZoneOutcome::NoChange { manifest } = outcome else {
        panic!("{label}: a numbered view must be forwarded byte for byte");
    };
    let routed: Vec<&BlockAction> = manifest.block_outcomes.iter().map(|b| &b.action).collect();
    assert!(
        matches!(
            routed.as_slice(),
            [BlockAction::NoCompressionApplied { content_type }] if content_type == "source_code"
        ),
        "{label}: expected one block routed as source_code, got {routed:?}"
    );
}

#[test]
fn numbered_code_is_forwarded_unchanged_and_never_starts_kompress() {
    let sources = [
        ("python", python_script_source(60)),
        ("go", go_source()),
        ("typescript", typescript_source()),
        ("rust", rust_source()),
    ];
    for (language, source) in &sources {
        for (style, separator) in [("read", "→"), ("cat -n", "\t")] {
            let view = numbered(source, separator);
            let label = format!("{language}, {style}");
            assert!(view.len() > PLAIN_TEXT_THRESHOLD, "{label}: {}", view.len());
            assert_eq!(
                detect_content_type(&view).content_type,
                ContentType::PlainText,
                "{label}: the numbers no longer hide the code, so this checks nothing"
            );

            assert_forwarded_as_code(dispatch(&body_with_tool_result(&view).0), &label);

            let string_content = body_of(&json!({
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": view}],
            }));
            assert_forwarded_as_code(dispatch(&string_content), &label);

            let chat = body_of(&json!({
                "model": "gpt-4o",
                "messages": [{"role": "tool", "tool_call_id": "c1", "content": view}],
            }));
            assert_forwarded_as_code(
                compress_openai_chat_live_zone(&chat, AuthMode::Payg, DEFAULT_MODEL).unwrap(),
                &label,
            );

            let responses = body_of(&json!({
                "model": "gpt-4o",
                "input": [{"type": "function_call_output", "call_id": "c1", "output": view}],
            }));
            assert_forwarded_as_code(
                compress_openai_responses_live_zone(&responses, AuthMode::Payg, DEFAULT_MODEL)
                    .unwrap(),
                &label,
            );
        }
    }

    // The slot is built on a background thread. Give a would-be start ample
    // time to show up before asserting it never did.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline && live_zone::kompress_init_runs() == 0 {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        live_zone::kompress_init_runs(),
        0,
        "Kompress must not be consulted for a numbered view of code"
    );
}

/// A single-file `grep -n -C1` view has a standalone `--` between every
/// disjoint group. Counting those separators puts only 180 of 239 rows below
/// the 80% cutoff, so the view would fall through to plain text even though
/// every source row carries a number.
#[test]
fn grep_context_separator_view_above_threshold_is_forwarded_as_code() {
    let view = grep_context_view();
    assert!(view.len() > PLAIN_TEXT_THRESHOLD, "{}", view.len());

    let rows = view.lines().count();
    let separators = view.lines().filter(|line| line.trim() == "--").count();
    let numbered = rows - separators;
    assert!(
        numbered * 5 < rows * 4,
        "counting separators must pull the view below the 80% cutoff: {numbered}/{rows}"
    );
    assert_eq!(
        detect_content_type(&view).content_type,
        ContentType::PlainText,
        "the numbered view still looks like plain text to the raw detector"
    );

    assert_forwarded_as_code(
        dispatch(&body_with_tool_result(&view).0),
        "grep -n -C1 tool_result",
    );

    let string_content = body_of(&json!({
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": view}],
    }));
    assert_forwarded_as_code(dispatch(&string_content), "grep -n -C1 string");

    let chat = body_of(&json!({
        "model": "gpt-4o",
        "messages": [{"role": "tool", "tool_call_id": "c1", "content": view}],
    }));
    assert_forwarded_as_code(
        compress_openai_chat_live_zone(&chat, AuthMode::Payg, DEFAULT_MODEL).unwrap(),
        "grep -n -C1 chat",
    );

    let responses = body_of(&json!({
        "model": "gpt-4o",
        "input": [{"type": "function_call_output", "call_id": "c1", "output": view}],
    }));
    assert_forwarded_as_code(
        compress_openai_responses_live_zone(&responses, AuthMode::Payg, DEFAULT_MODEL).unwrap(),
        "grep -n -C1 responses",
    );
}

/// The cases `tests/test_content_router_code_view.py` checks against the
/// Python router, so both proxies route a numbered view the same way.
#[test]
fn routing_matches_the_shared_python_cases() {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../../tests/parity/code_view_routing/cases.json"
    ))
    .expect("fixture is a JSON array");
    assert!(!cases.is_empty());

    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|case| {
            let routed = detect_routing_content_type(case["text"].as_str().unwrap()).content_type;
            let is_code = routed == ContentType::SourceCode;
            (is_code != case["is_code_view"].as_bool().unwrap())
                .then(|| format!("{} -> {routed:?}", case["id"]))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}
