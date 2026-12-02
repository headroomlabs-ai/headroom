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

/// True when an object key in `json` starts with [`SERDE_PRIVATE_PREFIX`]
/// once its escapes are decoded, so `"\u0024serde_json::private::Number"`
/// counts. Only object keys count: a string value or a number spelled
/// that way is ordinary data. Invalid JSON has no such key.
pub fn has_serde_private_key(json: &str) -> bool {
    if json.contains(SERDE_PRIVATE_PREFIX) {
        return true;
    }
    // Only a `\u` escape spells a prefix character other than literally.
    json.contains("\\u") && walk(json, Keys { dups_ok: true }) == Some(true)
}

/// True when `json` is valid JSON in which no object repeats a key, at
/// any depth. Keys are compared decoded, so `"a"` and `"\u0061"` are the
/// same key.
pub fn keys_are_unique(json: &str) -> bool {
    walk(json, Keys { dups_ok: false }).is_some()
}

/// Visit every object key of `json`: `Some(saw a private key)`, or `None`
/// when `json` is not JSON or (unless `dups_ok`) repeats a key.
fn walk(json: &str, keys: Keys) -> Option<bool> {
    let mut de = serde_json::Deserializer::from_str(json);
    let private = keys.deserialize(&mut de).ok()?;
    de.end().ok().map(|()| private)
}

#[derive(Clone, Copy)]
struct Keys {
    dups_ok: bool,
}

impl<'de> DeserializeSeed<'de> for Keys {
    type Value = bool;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Keys {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_i64<E>(self, _: i64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_u64<E>(self, _: u64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_f64<E>(self, _: f64) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_str<E>(self, _: &str) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_unit<E>(self) -> Result<bool, E> {
        Ok(false)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let mut private = false;
        while let Some(p) = seq.next_element_seed(self)? {
            private |= p;
        }
        Ok(private)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        let mut seen = HashSet::new();
        let mut private = false;
        while let Some(key) = map.next_key::<String>()? {
            private |= key.starts_with(SERDE_PRIVATE_PREFIX);
            if !self.dups_ok && !seen.insert(key) {
                return Err(de::Error::custom("duplicate key"));
            }
            private |= map.next_value_seed(self)?;
        }
        Ok(private)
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
        assert!(!has_serde_private_key(r#"{"\u0024other":1}"#));
    }
}
