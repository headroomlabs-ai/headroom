//! The shared allow/deny cases for terminal cleanup. Python's router
//! checks the same fixture through the PyO3 binding.

use std::path::PathBuf;

use headroom_core::transforms::terminal_command::command_allows_cleanup;
use serde_json::Value;

#[test]
fn shared_fixture_cases_hold() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/terminal_cleanup_commands.json");
    let cases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
    let wrong: Vec<&str> = cases
        .iter()
        .filter(|c| {
            command_allows_cleanup(c["command"].as_str().unwrap()) != c["allow"].as_bool().unwrap()
        })
        .map(|c| c["command"].as_str().unwrap())
        .collect();
    assert!(wrong.is_empty(), "wrong verdicts: {wrong:?}");
}
