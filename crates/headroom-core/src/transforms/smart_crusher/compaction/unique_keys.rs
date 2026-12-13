//! Whether parsing JSON text into a `serde_json::Value` loses something.
//!
//! `serde_json::Value` keeps the last value of a repeated key, and reads
//! an object keyed `$serde_json::private::*` as a number or raw value, so
//! any rewrite that goes through parsed values (SmartCrusher, the
//! csv-schema table) would drop what the text said, and a round-trip check
//! against the parsed values cannot see it. Callers decline such input
//! instead. Keys are checked decoded, so escapes cannot hide either case.

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use std::collections::HashSet;
use std::fmt;

/// Object keys that `serde_json` (built with `arbitrary_precision` and
/// `raw_value`, as in this crate) reads as a number or a raw value rather
/// than an object, so a parsed value no longer says what the text said.
pub const SERDE_PRIVATE_PREFIX: &str = "$serde_json::private::";

/// True when parsing `json` into a `serde_json::Value` keeps everything it
/// says: valid JSON, no repeated key, and no key `serde_json` reads as
/// something other than an object key ([`has_serde_private_key`]).
pub fn parses_faithfully(json: &str) -> bool {
    !has_serde_private_key(json) && keys_are_unique(json)
}

/// True when `json` holds [`SERDE_PRIVATE_PREFIX`] literally anywhere, or
/// is valid JSON with an object key that starts with it once its escapes
/// are decoded (`"\u0024serde_json::private::Number"`). An escaped
/// spelling counts only in a key: in a string value it is ordinary data.
///
/// Keys are read from the text, not through a `Deserializer`: with
/// `arbitrary_precision`, serde_json hands every float to a visitor as an
/// object under that very key, so a visitor cannot tell the two apart.
pub fn has_serde_private_key(json: &str) -> bool {
    if json.contains(SERDE_PRIVATE_PREFIX) {
        return true;
    }
    // Only a `\u` escape spells a prefix character other than literally.
    json.contains("\\u")
        && escaped_keys(json).any(|k| k.starts_with(SERDE_PRIVATE_PREFIX))
        && serde_json::from_str::<de::IgnoredAny>(json).is_ok()
}

/// The decoded object keys of `json` that hold an escape. A string literal
/// is a key exactly when the next non-space byte is `:`.
fn escaped_keys(json: &str) -> impl Iterator<Item = String> + '_ {
    let b = json.as_bytes();
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < b.len() {
            if b[i] != b'"' {
                i += 1;
                continue;
            }
            let start = i;
            let mut escaped = false;
            i += 1;
            while i < b.len() && b[i] != b'"' {
                escaped |= b[i] == b'\\';
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i += 1;
            let literal = json.get(start..i.min(b.len()))?;
            let next = b[i.min(b.len())..]
                .iter()
                .find(|c| !c.is_ascii_whitespace());
            if escaped && next == Some(&b':') {
                if let Ok(key) = serde_json::from_str::<String>(literal) {
                    return Some(key);
                }
            }
        }
        None
    })
}

/// True when `json` is valid JSON in which no object repeats a key, at
/// any depth. Keys are compared decoded, so `"a"` and `"a"` are the
/// same key.
pub fn keys_are_unique(json: &str) -> bool {
    let mut de = serde_json::Deserializer::from_str(json);
    Unique.deserialize(&mut de).is_ok() && de.end().is_ok()
}

#[derive(Clone, Copy)]
struct Unique;

impl<'de> DeserializeSeed<'de> for Unique {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Unique {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Unique)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key) {
                return Err(de::Error::custom("duplicate key"));
            }
            map.next_value_seed(Unique)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{has_serde_private_key, keys_are_unique};

    #[test]
    fn a_repeated_key_at_any_depth_is_found() {
        assert!(keys_are_unique(r#"[{"a":1,"b":{"c":[1,{"d":2}]}}]"#));
        assert!(!keys_are_unique(r#"[{"a":1,"a":2}]"#));
        assert!(!keys_are_unique(r#"[{"x":{"b":[{"d":1,"d":2}]}}]"#));
        assert!(!keys_are_unique(r#"{"a":1,"a":2}"#));
        assert!(keys_are_unique(r#"[{"a":1},{"a":2}]"#));
        assert!(!keys_are_unique("[1,"));
    }

    #[test]
    fn a_private_key_spelled_with_escapes_is_found_but_a_value_is_not() {
        assert!(has_serde_private_key(
            r#"{"$serde_json::private::Number":"1"}"#
        ));
        assert!(has_serde_private_key(
            r#"[{"a":{"\u0024serde_json::private::Number":"1"}}]"#
        ));
        assert!(has_serde_private_key(
            r#"{"$serde\u005fjson::private::RawValue":"[1]"}"#
        ));
        assert!(!has_serde_private_key(
            r#"{"k":"\u0024serde_json::private::Number"}"#
        ));
        assert!(!has_serde_private_key(
            r#"{"\u0024other":1.5,"s":"\u0000"}"#
        ));
        assert!(!has_serde_private_key(r#"[1.50,"nul\u0000"]"#));
        assert!(!has_serde_private_key(
            r#"{"\u0024serde_json::private::Number":"1""#
        ));
    }
}
