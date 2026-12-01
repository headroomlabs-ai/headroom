//! One `HEADROOM_COMPRESSION_DEADLINE_MS` deadline per live-zone request —
//! dedicated integration test file.
//!
//! The deadline is read once per Kompress instance and the instance is a
//! process-global slot, so the env var must be set before anything warms
//! it: this binary holds a single test. Do NOT add more tests to this file.
//!
//! Contract under test: every block of one request shares the request's
//! deadline, as Python's `ContentRouter.share_request_deadline` does. A
//! block dispatched after an earlier block used up the deadline is kept
//! verbatim instead of starting its own, fresh deadline.
//!
//! Needs the Kompress model in the local HuggingFace cache; on a cold
//! cache (or a no-ml build) it reports that and checks nothing.

mod common;

use common::{body_of, kompress_available, plain_prose};
use headroom_core::transforms::{BlockAction, LiveZoneOutcome};
use serde_json::json;

/// Long enough that the first block alone runs past the deadline even on
/// fast hardware (tens of 350-word chunks).
const FIRST_BLOCK_BYTES: usize = 60_000;
const DEADLINE_MS: &str = "300";

#[test]
fn a_later_block_does_not_restart_the_request_deadline() {
    std::env::set_var("HEADROOM_COMPRESSION_DEADLINE_MS", DEADLINE_MS);
    if !kompress_available() {
        eprintln!("NOTE: cold model cache (or a no-ml build) — nothing to check on this host.");
        return;
    }

    // Trimmed, single-spaced prose: kept whole, it rejoins byte-identical,
    // so a block the deadline skips is a NoOp rather than a rewrite.
    let first = plain_prose(FIRST_BLOCK_BYTES).trim_end().to_string();
    let second = plain_prose(6_000).trim_end().to_string();
    let body = body_of(&json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 64,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_first", "content": first},
                {"type": "tool_result", "tool_use_id": "toolu_second", "content": second},
            ],
        }],
    }));

    let manifest = match common::dispatch(&body) {
        LiveZoneOutcome::Modified { manifest, .. } | LiveZoneOutcome::NoChange { manifest } => {
            manifest
        }
    };
    let action = |block: usize| {
        manifest
            .block_outcomes
            .iter()
            .find(|b| b.block_index == Some(block))
            .unwrap_or_else(|| panic!("block {block} missing from manifest: {manifest:?}"))
            .action
            .clone()
    };

    assert!(
        matches!(action(0), BlockAction::Compressed { .. }),
        "the first block starts inside the deadline and must compress its first \
         chunks; got {:?}",
        action(0)
    );
    assert!(
        !matches!(action(1), BlockAction::Compressed { .. }),
        "the second block starts after the first used up the {DEADLINE_MS} ms request \
         deadline, so it must be kept verbatim, not compressed on a fresh deadline; \
         got {:?}",
        action(1)
    );
}
