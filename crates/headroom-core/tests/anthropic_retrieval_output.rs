//! The answer to a `headroom_retrieve` call is the original the model asked
//! for. Compressing it again would hand the model the same marker it just
//! resolved, so the Anthropic live zone must leave it byte-for-byte alone.

use headroom_core::ccr::{CcrStore, InMemoryCcrStore};
use headroom_core::transforms::live_zone::{
    compress_anthropic_live_zone_with_ccr, AuthMode, BlockAction, ExclusionReason, LiveZoneOutcome,
    DEFAULT_MODEL,
};
use serde_json::{json, Value};

fn rows() -> String {
    let rows: Vec<Value> = (0..300)
        .map(|i| json!({"id": i, "region": "eu-west-1", "status": "ok", "ms": 40 + i % 3}))
        .collect();
    serde_json::to_string(&rows).unwrap()
}

fn run(body: &Value, store: &dyn CcrStore) -> LiveZoneOutcome {
    let raw = serde_json::to_vec(body).unwrap();
    compress_anthropic_live_zone_with_ccr(&raw, 0, AuthMode::Payg, DEFAULT_MODEL, Some(store))
        .unwrap()
}

fn conversation(calls: &[(&str, &str)]) -> Value {
    let uses: Vec<Value> = calls
        .iter()
        .map(|(id, name)| json!({"type": "tool_use", "id": id, "name": name, "input": {}}))
        .collect();
    let results: Vec<Value> = calls
        .iter()
        .map(|(id, _)| json!({"type": "tool_result", "tool_use_id": id, "content": rows()}))
        .collect();
    json!({"model": DEFAULT_MODEL, "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": uses},
        {"role": "user", "content": results},
    ]})
}

#[test]
fn retrieval_output_is_left_alone() {
    for name in ["headroom_retrieve", "mcp__headroom__headroom_retrieve"] {
        let store = InMemoryCcrStore::new();
        let LiveZoneOutcome::NoChange { manifest } = run(&conversation(&[("t1", name)]), &store)
        else {
            panic!("{name}: a retrieved original was compressed again");
        };
        assert!(matches!(
            manifest.block_outcomes[0].action,
            BlockAction::Excluded {
                reason: ExclusionReason::RetrievalOutput
            }
        ));
        assert!(store.is_empty());
    }
}

#[test]
fn sibling_results_are_still_compressed() {
    let store = InMemoryCcrStore::new();
    let body = conversation(&[("t1", "headroom_retrieve"), ("t2", "query_db")]);
    let LiveZoneOutcome::Modified { new_body, .. } = run(&body, &store) else {
        panic!("the query_db result should compress");
    };
    let out: Value = serde_json::from_str(new_body.get()).unwrap();
    let blocks = &out["messages"][2]["content"];
    assert_eq!(blocks[0]["content"], json!(rows()));
    assert_ne!(blocks[1]["content"], json!(rows()));
}

#[test]
fn a_similar_tool_name_gets_no_exemption() {
    let store = InMemoryCcrStore::new();
    let body = conversation(&[("t1", "my_headroom_retriever")]);
    assert!(matches!(
        run(&body, &store),
        LiveZoneOutcome::Modified { .. }
    ));
}
