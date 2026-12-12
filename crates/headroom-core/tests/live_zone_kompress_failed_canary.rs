//! A Kompress that failed its startup canary is not ready — dedicated
//! integration test file.
//!
//! The canary runs once, while the process-global Kompress slot settles, so
//! its threshold must be set before anything warms the slot: this binary
//! holds a single test. Do NOT add more tests to this file.
//!
//! Contract under test: `warm_live_zone_compressors` reports whether
//! Kompress is loaded AND ready to compress. A model that loaded but failed
//! the latency canary passes every block through, so warmup must say
//! `false`, as it does for a cold cache.
//!
//! Discriminates only where the model loads (a warm HuggingFace cache and a
//! loadable ONNX Runtime); elsewhere warmup is `false` for that reason and
//! the assertions hold trivially.

mod common;

use common::{body_with_tool_result, dispatch, plain_prose};
use headroom_core::transforms::live_zone;
use headroom_core::transforms::LiveZoneOutcome;

#[test]
fn a_failed_canary_is_not_reported_ready() {
    // Any real inference is slower than a microsecond: the canary fails.
    std::env::set_var("HEADROOM_KOMPRESS_CANARY_SECONDS", "0.000001");

    assert!(
        !live_zone::warm_live_zone_compressors(),
        "Kompress failed its canary and passes everything through, so warmup \
         must not report it ready"
    );

    let (body, _) = body_with_tool_result(&plain_prose(5_200));
    assert!(
        matches!(dispatch(&body), LiveZoneOutcome::NoChange { .. }),
        "a Kompress that failed its canary must leave the body untouched"
    );
}
