//! Whether JSON text has an object with the same key twice.
//!
//! `serde_json::Value` keeps the last value of a repeated key, so any
//! rewrite that goes through parsed values (SmartCrusher, the csv-schema
//! table) would drop the earlier ones, and a round-trip check against the
//! parsed values cannot see it. Callers decline such input instead.

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use std::collections::HashSet;
use std::fmt;

/// Object keys that `serde_json` (built with `arbitrary_precision` and
/// `raw_value`, as in this crate) reads as a number or a raw value rather
/// than an object, so a parsed value no longer says what the text said.
pub const SERDE_PRIVATE_PREFIX: &str = "$serde_json::private::";

/// True when parsing `json` into a `serde_json::Value` keeps everything it
/// says: valid JSON, no repeated key, and no key `serde_json` reads as
/// something other than an object key ([`SERDE_PRIVATE_PREFIX`]).
pub fn parses_faithfully(json: &str) -> bool {
    !json.contains(SERDE_PRIVATE_PREFIX) && keys_are_unique(json)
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
    use super::keys_are_unique;

    #[test]
    fn a_repeated_key_at_any_depth_is_found() {
        assert!(keys_are_unique(r#"[{"a":1,"b":{"c":[1,{"d":2}]}}]"#));
        assert!(!keys_are_unique(r#"[{"a":1,"a":2}]"#));
        assert!(!keys_are_unique(r#"[{"x":{"b":[{"d":1,"d":2}]}}]"#));
        assert!(!keys_are_unique(r#"{"a":1,"a":2}"#));
        assert!(keys_are_unique(r#"[{"a":1},{"a":2}]"#));
        assert!(!keys_are_unique("[1,"));
    }
}
