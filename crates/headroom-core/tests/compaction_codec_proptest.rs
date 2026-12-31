//! Property tests for the csv-schema codec.
//!
//! - **Soundness.** Whatever a producer labels lossless decodes, from the
//!   text alone, to exactly its input (types, key order, number tokens).
//! - **Completeness.** For "clean" input (keys without grammar characters,
//!   one key order, no removal markers in the data) the render is lossless:
//!   the formatter and the decoder agree on every value.
//! - **Totality.** Decoding any edit of a render never panics, and text
//!   holding a removal marker never decodes to a value.
//!
//! Case counts: `PROPTEST_CASES` (default 256 per property).

use headroom_core::transforms::smart_crusher::compaction::verify::REMOVAL_MARKERS;
use headroom_core::transforms::smart_crusher::compaction::{
    compact, decode, decodes_to, same_json, ClassifyConfig, CompactConfig, CsvSchemaFormatter,
    Formatter,
};
use headroom_core::transforms::smart_crusher::{SmartCrusher, SmartCrusherConfig};
use proptest::prelude::*;
use serde_json::{Map, Value};

/// Strings that stress the grammar: CSV and JSON lookalikes, line breaks,
/// padding, NUL, non-ASCII.
fn tricky_string() -> impl Strategy<Value = String> {
    let pool = prop::sample::select(vec![
        "",
        "null",
        "true",
        "false",
        "007",
        "1.0",
        "1e3",
        "-0",
        "NaN",
        "Infinity",
        "[]",
        "{}",
        "[1]",
        "{\"a\":1}",
        "\"q\"",
        "a,b",
        "say \"hi\"",
        " lead",
        "trail ",
        " ",
        "\t",
        "\r",
        "\n",
        "\r\n",
        "x\ny",
        "nul\0",
        "😀",
        "ü",
        "__key:",
        "__buckets:k",
        "[1]{a:int}",
        "@a=[]",
        ",",
        "\"",
        "\"\"",
        "<<",
        ">>",
    ]);
    prop_oneof![
        pool.prop_map(str::to_string),
        "[a-z ,\"\\n\\r\\t:{}\\[\\]0-9.\\-😀]{0,12}",
    ]
}

fn number() -> impl Strategy<Value = Value> {
    let tokens = prop::sample::select(vec![
        "0",
        "-0",
        "1",
        "-1",
        "1.0",
        "-0.0",
        "1.50",
        "1e3",
        "1E3",
        "1e-5",
        "2.5E+10",
        "9007199254740993",
        "18446744073709551616",
        "-9223372036854775809",
        "1e400",
        "123456789012345678901234567890.25",
    ]);
    prop_oneof![
        tokens.prop_map(|t| serde_json::from_str(t).unwrap()),
        any::<i64>().prop_map(Value::from),
        (-1e6f64..1e6).prop_map(|f| serde_json::from_str(&format!("{f:?}")).unwrap()),
    ]
}

fn scalar() -> impl Strategy<Value = Value> {
    prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::Bool),
        number(),
        tricky_string().prop_map(Value::String),
    ]
}

/// A cell value: scalars, small JSON containers, and arrays of objects
/// (which may become `table` cells).
fn value() -> BoxedStrategy<Value> {
    scalar()
        .prop_recursive(3, 24, 4, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 0..4).prop_map(Value::Array),
                prop::collection::vec(("[a-c]", inner.clone()), 0..3)
                    .prop_map(|kv| Value::Object(kv.into_iter().collect::<Map<_, _>>())),
                records(KEYS_CLEAN, inner, 2..5),
            ]
        })
        .boxed()
}

const KEYS_CLEAN: &[&str] = &["id", "kind", "name", "v", "zeta", "alpha", "n_1", "ü"];
const KEYS_TRICKY: &[&str] = &[
    "id", "kind", "", "a.b", ":", "a:int", ",", "{}", "\"", "x\ny", "__key:", "@", "a=b",
];

/// Records over `keys`, each a subsequence of `keys` (so all rows share
/// one key order), plus a `kind` discriminator to exercise buckets.
fn records(
    keys: &'static [&'static str],
    cell: impl Strategy<Value = Value> + Clone,
    rows: std::ops::Range<usize>,
) -> impl Strategy<Value = Value> {
    let row = (
        prop::collection::vec((any::<bool>(), cell), keys.len()),
        0..3usize,
    )
        .prop_map(move |(cells, kind)| {
            let mut m = Map::new();
            for (k, (keep, v)) in keys.iter().zip(cells) {
                if *k == "kind" {
                    m.insert("kind".into(), Value::String(["a", "b", "c"][kind].into()));
                } else if keep {
                    m.insert((*k).to_string(), v);
                }
            }
            Value::Object(m)
        });
    prop::collection::vec(row, rows).prop_map(Value::Array)
}

fn items(keys: &'static [&'static str]) -> impl Strategy<Value = Vec<Value>> {
    records(keys, value(), 0..14).prop_map(|v| match v {
        Value::Array(rows) => rows,
        _ => unreachable!(),
    })
}

fn render(items: &[Value]) -> String {
    let cfg = CompactConfig {
        classify: ClassifyConfig {
            emit_opaque_markers: false,
            ..ClassifyConfig::default()
        },
        ..CompactConfig::default()
    };
    CsvSchemaFormatter::new().format(&compact(items, &cfg))
}

fn same(a: &[Value], b: &[Value]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_json(x, y))
}

fn clean(v: &Value) -> bool {
    match v {
        Value::String(s) => !REMOVAL_MARKERS.iter().any(|m| s.contains(m)),
        Value::Array(xs) => xs.iter().all(clean),
        Value::Object(o) => !o.contains_key("_compaction") && o.values().all(clean),
        _ => true,
    }
}

fn mutate(text: &str, edits: &[(usize, u8, usize)]) -> String {
    const ALPHABET: &[&str] = &[
        "",
        ",",
        "\"",
        "\n",
        "\r",
        "[",
        "]",
        "{",
        "}",
        ":",
        ".",
        "0",
        "9",
        "?",
        "*",
        "@",
        "=",
        "__order:",
        "__key:",
        "__buckets:",
        "<<ccr:",
        "__dropped:",
        "null",
        "true",
        "table",
        " ",
    ];
    let mut chars: Vec<char> = text.chars().collect();
    for &(pos, op, pick) in edits {
        let at = if chars.is_empty() {
            0
        } else {
            pos % (chars.len() + 1)
        };
        let ins: Vec<char> = ALPHABET[pick % ALPHABET.len()].chars().collect();
        match op % 4 {
            0 => {
                chars.splice(at..at, ins);
            }
            1 if at < chars.len() => {
                chars.remove(at);
            }
            2 if at < chars.len() => {
                chars.splice(at..at + 1, ins);
            }
            _ => chars.truncate(at),
        }
    }
    chars.into_iter().collect()
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: std::env::var("PROPTEST_CASES").ok().and_then(|c| c.parse().ok()).unwrap_or(256),
        .. ProptestConfig::default()
    })]

    #[test]
    fn clean_input_renders_losslessly(items in items(KEYS_CLEAN)) {
        prop_assume!(items.iter().all(clean));
        let text = render(&items);
        if items.len() >= 2 {
            let decoded = decode(&text);
            prop_assert!(
                decoded.as_deref().is_some_and(|d| same(d, &items)),
                "render:\n{text}\ndecoded: {decoded:?}\nitems: {items:?}"
            );
        }
    }

    #[test]
    fn a_lossless_label_is_always_true(items in items(KEYS_TRICKY)) {
        let text = render(&items);
        if decodes_to(&text, &items) {
            prop_assert!(same(&decode(&text).unwrap(), &items));
        }
        let crusher = SmartCrusher::new(SmartCrusherConfig {
            lossless_min_savings_ratio: 0.0,
            max_items_after_crush: 3,
            ..SmartCrusherConfig::default()
        });
        let result = crusher.crush_array(&items, "", 1.0);
        if result.strategy_info.starts_with("lossless:") {
            let text = result.compacted.expect("lossless result has a render");
            let decoded = decode(&text);
            prop_assert!(decoded.as_deref().is_some_and(|d| same(d, &items)), "{text}");
        }
    }

    #[test]
    fn edits_never_panic_or_hide_a_marker(
        items in items(KEYS_TRICKY),
        edits in prop::collection::vec((any::<usize>(), any::<u8>(), any::<usize>()), 1..6),
    ) {
        let text = mutate(&render(&items), &edits);
        let decoded = decode(&text);
        if REMOVAL_MARKERS.iter().any(|m| text.contains(m)) {
            prop_assert!(decoded.is_none(), "{text:?}");
        }
    }
}
