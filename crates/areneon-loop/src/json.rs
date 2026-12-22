//! A minimal JSON value with RFC 8785 (JCS) serialisation, for the values this crate hashes.
//!
//! Only integers are supported (the contracts carry no floats), so the number rules of RFC 8785 reduce
//! to decimal integers.

use std::fmt::Write;

/// A JSON value of the shapes the identity and stream labels use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// A string value.
    #[must_use]
    pub fn str(value: &str) -> Self {
        Self::Str(value.to_owned())
    }

    /// An object from `(key, value)` pairs; the order given is irrelevant to the canonical bytes.
    #[must_use]
    pub fn obj<const N: usize>(pairs: [(&str, Json); N]) -> Self {
        Self::Obj(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    /// The same value of a parsed document; `None` when it holds a number that is not a whole number of 63 bits.
    #[must_use]
    pub fn from_value(value: &serde_json::Value) -> Option<Self> {
        use serde_json::Value;
        Some(match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => Self::Int(n.as_i64()?),
            Value::String(s) => Self::str(s),
            Value::Array(items) => {
                Self::Arr(items.iter().map(Self::from_value).collect::<Option<_>>()?)
            }
            Value::Object(pairs) => Self::Obj(
                pairs
                    .iter()
                    .map(|(key, value)| Some((key.clone(), Self::from_value(value)?)))
                    .collect::<Option<_>>()?,
            ),
        })
    }

    /// The canonical (RFC 8785) serialisation.
    #[must_use]
    pub fn jcs(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Str(s) => write_string(s, out),
            Self::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Self::Obj(pairs) => {
                let mut sorted: Vec<&(String, Json)> = pairs.iter().collect();
                sorted.sort_by(|a, b| a.0.encode_utf16().cmp(b.0.encode_utf16()));
                out.push('{');
                for (i, (key, value)) in sorted.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_string(key, out);
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::Json;

    #[test]
    fn keys_sort_by_utf16_units_and_scalars_print_plainly() {
        let value = Json::obj([
            ("n", Json::Null),
            ("b", Json::Int(-7)),
            ("a", Json::Bool(true)),
            ("\u{10000}", Json::Bool(false)),
            ("\u{ffff}", Json::Arr(vec![Json::Int(0), Json::str("x")])),
        ]);
        // U+10000 is the surrogate pair D800 DC00, which sorts before U+FFFF.
        assert_eq!(
            value.jcs(),
            "{\"a\":true,\"b\":-7,\"n\":null,\"\u{10000}\":false,\"\u{ffff}\":[0,\"x\"]}"
        );
    }

    #[test]
    fn strings_escape_exactly_what_rfc_8785_escapes() {
        let value = Json::str("a\"b\\c\u{8}\u{c}\n\r\t\u{1}\u{1f}é/");
        assert_eq!(
            value.jcs(),
            "\"a\\\"b\\\\c\\b\\f\\n\\r\\t\\u0001\\u001fé/\""
        );
    }
}
