//! The live zone runs lossless reformats before any lossy compressor,
//! and terminal cleanup only on the output of a known build command.
//!
//! One test function on purpose: it flips `HEADROOM_LOSSLESS_COMPACTION`
//! and `HEADROOM_LOSSLESS`, which every dispatch in this binary reads, so
//! nothing else may run alongside it.

mod common;

use common::{body_of, body_with_tool_result};
use headroom_core::ccr::backends::InMemoryCcrStore;
use headroom_core::ccr::CcrStore;
use headroom_core::transforms::live_zone::{
    compress_anthropic_live_zone_with_ccr, AuthMode, BlockAction, LiveZoneOutcome, DEFAULT_MODEL,
};
use headroom_core::transforms::pipeline::reformats::{
    lossless_pass, path_heading::path_unheading, LOSSLESS_STRATEGIES,
};
use headroom_core::transforms::{detect_content_type, ContentType};
use serde_json::{json, Value};

/// A coloured install log whose warnings repeat. No `\r` progress frames:
/// a bare `\r` is never treated as a redraw, so such a line declines
/// terminal cleanup.
fn install_log() -> String {
    let mut s = String::new();
    for i in 0..120 {
        s.push_str(&format!("\x1b[32mCollecting\x1b[0m package-{i}\n"));
        s.push_str(&format!("  100% downloading package-{i}.whl\n"));
    }
    for _ in 0..40 {
        s.push_str("\x1b[33mWARNING: retrying connection to the package index\x1b[0m\n");
    }
    s
}

fn run(text: &str, store: &InMemoryCcrStore) -> (Option<String>, BlockAction) {
    let (body, _) = body_with_tool_result(text);
    dispatch(&body, 0, store)
}

/// `text` as the result of the tool call `name` with `input`.
fn run_tool(name: &str, input: Value, text: &str) -> (Option<String>, BlockAction) {
    let body = body_of(&json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": name, "input": input},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": text},
            ]},
        ],
    }));
    dispatch(&body, 2, &InMemoryCcrStore::new())
}

fn run_command(command: &str, text: &str) -> (Option<String>, BlockAction) {
    run_tool("Bash", json!({ "command": command }), text)
}

fn dispatch(
    body: &[u8],
    message: usize,
    store: &InMemoryCcrStore,
) -> (Option<String>, BlockAction) {
    let outcome =
        compress_anthropic_live_zone_with_ccr(body, 0, AuthMode::Payg, DEFAULT_MODEL, Some(store))
            .expect("dispatcher");
    let (content, manifest) = match outcome {
        LiveZoneOutcome::Modified { new_body, manifest } => {
            let v: Value = serde_json::from_str(new_body.get()).unwrap();
            let content = v["messages"][message]["content"][0]["content"]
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
    let expected = lossless_pass(&text, content_type).expect("lossless pass applies");

    // 1. Lossless output, no retrieval marker, nothing stored. With no
    //    command signal the colour codes stay: only exact folds ran.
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
    assert!(content.contains('\x1b'));
    assert!(content.contains("100% downloading package-119.whl\n"));
    assert!(content.contains("... (repeated 40 times)"));
    assert_eq!(store.len(), 0);

    // 2. Deterministic: the same input gives the same bytes.
    assert_eq!(
        run(&text, &InMemoryCcrStore::new()).0.as_deref(),
        Some(content.as_str())
    );

    // 3. Terminal cleanup runs on a build command's output, and is not a
    //    lossless strategy: the label says `terminal_cleanup` even when a
    //    fold ran after it. No marker: colour is not information.
    //    An unknown program gets the exact folds only.
    let (script, _) = run_command("./install.sh", &text);
    assert_eq!(script.as_deref(), Some(content.as_str()));
    let (built, action) = run_command("cargo build 2>&1 | tail -400", &text);
    assert!(
        matches!(
            action,
            BlockAction::Compressed {
                strategy: "terminal_cleanup",
                ..
            }
        ),
        "{action:?}"
    );
    assert!(!LOSSLESS_STRATEGIES.contains(&"terminal_cleanup"));
    let built = built.expect("cleaned");
    assert!(!built.contains('\x1b') && !built.contains("<<ccr:"));
    assert!(built.contains("... (repeated 40 times)"));

    //    Terminal cleanup has no minimum size: a short coloured test run,
    //    far below the 5 KiB PlainText threshold that keeps lossy
    //    compressors away, still loses its escapes and nothing else.
    let small = "\x1b[32m.\x1b[0m\x1b[32m.\x1b[0m\x1b[31mF\x1b[0m\n\x1b[1m\x1b[31mFAILED\x1b[0m tests/test_a.py::test_x - assert 1 == 2\n\x1b[31m1 failed\x1b[0m, \x1b[32m2 passed\x1b[0m in 0.01s\n";
    let (small_out, action) = run_command("cargo test", small);
    assert!(
        matches!(
            action,
            BlockAction::Compressed {
                strategy: "terminal_cleanup",
                ..
            }
        ),
        "{action:?}"
    );
    assert_eq!(
        small_out.as_deref(),
        Some("..F\nFAILED tests/test_a.py::test_x - assert 1 == 2\n1 failed, 2 passed in 0.01s\n")
    );

    //    A file read, a Read tool call, or no matching call at all: the
    //    colour codes are the file's bytes and reach the provider as is.
    let small_store = InMemoryCcrStore::new();
    for (out, label) in [
        (run_command("cat test.log", small).0, "cat"),
        (
            run_command("cd /repo && sed -n 1,40p test.log", small).0,
            "sed -n",
        ),
        (
            run_tool("Read", json!({"file_path": "test.log"}), small).0,
            "Read",
        ),
        (run(small, &small_store).0, "no signal"),
    ] {
        assert_eq!(out.as_deref().unwrap_or(small), small, "{label}");
    }
    assert_eq!(small_store.len(), 0);
    let (read_large, _) = run_command("cat install.log", &text);
    assert!(read_large.unwrap_or_else(|| text.clone()).contains('\x1b'));

    //    A tool_use id shared by a build command and a Read call: the result
    //    cannot be tied to the build, so it keeps its bytes.
    let shared_id = body_of(&json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "cargo build"}},
                {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "test.log"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": small},
            ]},
        ],
    }));
    let (shared_out, _) = dispatch(&shared_id, 2, &InMemoryCcrStore::new());
    assert_eq!(shared_out.as_deref().unwrap_or(small), small);

    //    A filter stage that reads a file, an unlisted subcommand, a Make
    //    variable definition (it can select another recipe), or a bare `make`
    //    (the project's default goal may print a file): no cleanup.
    for command in [
        "cargo build | grep x a.py",
        "cargo run",
        "make",
        "make show",
        "make -DSHOW_LOG test",
    ] {
        let (out, _) = run_command(command, small);
        assert_eq!(out.as_deref().unwrap_or(small), small, "{command}");
    }

    //    An option value read as the subcommand: `test` is npm's prefix
    //    directory here, and npm runs the unlisted `show` script.
    let (prefixed, _) = run_command("npm --prefix test --silent run show", small);
    assert_eq!(prefixed.as_deref().unwrap_or(small), small);

    //    Byte-exact mode: no terminal cleanup, even for a build command.
    std::env::set_var("HEADROOM_LOSSLESS", "1");
    let (exact_small, _) = run_command("cargo test", small);
    let (exact_large, exact_action) = run_command("cargo build", &text);
    std::env::remove_var("HEADROOM_LOSSLESS");
    assert_eq!(exact_small, None);
    assert!(exact_large.unwrap_or_else(|| text.clone()).contains('\x1b'));
    assert!(
        !matches!(
            exact_action,
            BlockAction::Compressed {
                strategy: "terminal_cleanup",
                ..
            }
        ),
        "{exact_action:?}"
    );

    // 4. NUL-separated names (`git ls-files -z`) are data, not terminal
    //    decoration: they reach the provider unchanged.
    let nul_list = "README.md\0Cargo.toml\0Cargo.lock\0AGENTS.md\0";
    assert_eq!(run(nul_list, &InMemoryCcrStore::new()).0, None);

    //    Records separated by bare CRs (a file read as is) are data, not a
    //    progress redraw, even when they share a shape: they reach the
    //    provider byte for byte, separators included.
    for cr_records in [
        "alpha record\rbeta record!\rfinal record!\n",
        "record 111\rrecord 222\rrecord 333\n",
    ] {
        let (cr_out, _) = run(cr_records, &InMemoryCcrStore::new());
        assert_eq!(
            cr_out.as_deref().unwrap_or(cr_records),
            cr_records,
            "CR-separated records changed"
        );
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

    //    Rows directly under `./` or `../` are files when a listing command
    //    printed them and may be commands to run anywhere else: the same rows
    //    fold only for the listing, below and above the byte threshold.
    for root in ["./", "../"] {
        for rows in [3, 400] {
            let names: String = (0..rows).map(|i| format!("prepare-{i}.sh\n")).collect();
            let steps: String = names.lines().map(|n| format!("{root}{n}\n")).collect();
            for command in [
                "cat steps.sh",
                "find . -name steps.sh -exec cat {} +",
                "rg --no-filename prepare steps.sh",
                "./find .",
                "/home/me/repo/find .",
                "python3 -m find",
                "cd . > >(cat steps.sh) && find . -name absent",
                "find . -name steps.sh -exec>/dev/stderr cat '{}' +",
                "find . -name steps.sh -exec>&1 cat steps.sh ';'",
                "find . | sort>&1 steps.sh",
                "find . | sort \"2\">&1",
                "timeout 2> find 5 cat steps.sh",
            ] {
                let (out, _) = run_command(command, &steps);
                assert_eq!(out.as_deref().unwrap_or(&steps), steps, "{command}");
            }
            let (out, _) = run(&steps, &InMemoryCcrStore::new());
            assert_eq!(out.as_deref().unwrap_or(&steps), steps, "no command");
            for command in [
                format!("find {root} -name '*.sh'"),
                format!("rg --files {root}"),
                format!("cd . && /usr/bin/find {root} -type f"),
            ] {
                let (out, action) = run_command(&command, &steps);
                assert!(
                    matches!(
                        action,
                        BlockAction::Compressed {
                            strategy: "path_heading",
                            ..
                        }
                    ),
                    "{command}: {action:?}"
                );
                let out = out.expect("folded");
                assert_eq!(out, format!("{root}\n{names}"), "{command}");
                assert_eq!(path_unheading(&out), steps, "{command}");
            }
        }
    }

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

    //    Byte-exact mode: the table restores parsed values, not the
    //    original JSON text (indentation, escapes), so no table ships,
    //    above or below the byte threshold.
    let pretty = format!(
        "[\n  {{\"{key}\": \"a\\u0041\"}},\n  {{\"{key}\": \"b\"}},\n  {{\"{key}\": \"c\"}}\n]"
    );
    assert!(pretty.len() < 512);
    let (pretty_default, action) = run(&pretty, &InMemoryCcrStore::new());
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
    assert_ne!(pretty_default.as_deref(), Some(pretty.as_str()));
    std::env::set_var("HEADROOM_LOSSLESS", "1");
    let (pretty_exact, _) = run(&pretty, &InMemoryCcrStore::new());
    let (array_exact, array_action) = run(&array, &InMemoryCcrStore::new());
    std::env::remove_var("HEADROOM_LOSSLESS");
    assert_eq!(pretty_exact.as_deref().unwrap_or(&pretty), pretty);
    assert!(
        !matches!(
            array_action,
            BlockAction::Compressed {
                strategy: "csv_schema",
                ..
            }
        ),
        "{array_action:?}"
    );
    assert!(array_exact
        .unwrap_or_else(|| array.clone())
        .contains(&rows[0]));

    // 7. The kill switch turns every lossless reformat and terminal
    //    cleanup off.
    std::env::set_var("HEADROOM_LOSSLESS_COMPACTION", "0");
    let (off_content, action) = run(&text, &InMemoryCcrStore::new());
    std::env::remove_var("HEADROOM_LOSSLESS_COMPACTION");
    assert_ne!(off_content.as_deref(), Some(content.as_str()));
    std::env::set_var("HEADROOM_LOSSLESS_COMPACTION", "0");
    let (small_off, small_action) = run_command("cargo test", small);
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
